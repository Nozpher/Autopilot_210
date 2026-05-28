import os
os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'
os.environ['QT_QPA_PLATFORM'] = 'xcb'

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
import time
from pymavlink import mavutil

# =============================================================================
#  НАСТРОЙКИ
# =============================================================================

# Адаптивный PID бокового слежения (roll)
PID_KP           = 447
PID_KI           = 9.9
PID_KD           = 0.5
PID_KP_BOUNDS    = (80, 950)
PID_KD_BOUNDS    = (0.05, 4)
PID_ADAPT_RATE   = 0.07
MAX_INTEGRAL     = 2.0

# Отдельный PD для yaw в CHASE (не связан с roll)
YAW_CHASE_KP     = 800  # пропорциональная часть по err_x
YAW_CHASE_KD     = 1.9   # демпфирование по скорости цели в кадре

# Удержание высоты (PI)
KP_ALT           = 40
KI_ALT           = 8.0
ALT_DEADBAND     = 0.10

# RC питч (ch2): <1500 = нос вниз (вперёд), >1500 = нос вверх (назад/тормоз)
SEEK_PITCH  = 1460   # поиск: лёгкий нос вниз
HOVER_PITCH = 1500   # нейтраль / зависание
CHASE_PITCH = 1300   # нагон: агрессивный нос вниз

# Торможение при промахе (post_miss): нос вверх пропорционально скорости
BRAKE_KP         = 60    # RC/( м/с ): при 4 м/с → +240 → pitch=1740
BRAKE_PITCH_MAX  = 1780  # ограничение сверху
BRAKE_SPEED_MIN  = 0.8   # м/с: ниже этой скорости — обычный SEEK_PITCH

HOVER_THROTTLE      = 1500
KP_THROTTLE         = 120
CHASE_DESCENT_RATE  = 2.5

# Пороги переходов (CENTER → CHASE)
CENTER_THRESH       = 0.1  # |err_x| < → CHASE
MIN_DETECT_FRAMES   = 2     # подтверждающих кадров SEEK → CENTER
MAX_LOST_FRAMES     = 2     # кадров предсказания при срыве детекции
PRED_VEL_ALPHA      = 0.35
TURN_LEAD_OFFSET    = 0.0  # fractional offset: shifts effective center in turn direction

# Поиск с вращением в направлении последнего доворота
SEEK_YAW_RATE = 55

# Сглаживание RC по каналам [roll, pitch, throttle, yaw]
ALPHA_SEEK   = [0.50, 0.50, 0.45, 0.50]
ALPHA_CENTER = [0.65, 0.60, 0.55, 0.65]
ALPHA_CHASE  = [0.75, 0.60, 0.55, 0.75]

# =============================================================================

SEEK   = 'SEEK'
CENTER = 'CENTER'
CHASE  = 'CHASE'


# =============================================================================
#  MAVLink
# =============================================================================

class MAVLinkUART:
    def __init__(self):
        self.master = mavutil.mavlink_connection('udp:127.0.0.1:14550')
        self.master.wait_heartbeat()
        self.target_system    = self.master.target_system
        self.target_component = self.master.target_component


def send_rc(uart, ch):
    uart.master.mav.rc_channels_override_send(
        uart.target_system, uart.target_component,
        int(ch[0]), int(ch[1]), int(ch[2]), int(ch[3]), 0, 0, 0, 0
    )


def smooth_rc(prev, new, alphas):
    return [int(a * n + (1.0 - a) * p) for p, n, a in zip(prev, new, alphas)]


# =============================================================================
#  Адаптивный PID
# =============================================================================

class AdaptivePIDController:
    """
    Нелинейный gain scheduling + медленная онлайн-адаптация базовых коэффициентов.

    Gain scheduling:
      Kp растёт с |ошибкой| и снижается при приближении к цели (area_norm).
      Kd растёт с |производной ошибки|, тоже снижается вблизи.
      Ki уменьшается вблизи цели — предотвращает windup.

    Онлайн-адаптация (медленная):
      Частые смены знака → осцилляция → снижаем Kp, поднимаем Kd.
      Стабильная большая ошибка → Kp медленно растёт.
    """

    def __init__(self, kp, ki, kd,
                 kp_bounds=(80, 850), kd_bounds=(0.05, 4.0), adapt_rate=0.025):
        self.kp_base = kp
        self.ki_base = ki
        self.kd_base = kd
        self.kp_min, self.kp_max = kp_bounds
        self.kd_min, self.kd_max = kd_bounds
        self.adapt_rate = adapt_rate
        self.integral   = 0.0
        self.prev_err   = 0.0
        self._err_buf   = []

    def _kp(self, err_mag, area_norm):
        k = self.kp_base * (1.0 + 1.2 * err_mag) / (1.0 + 7.0 * area_norm)
        return max(self.kp_min, min(self.kp_max, k))

    def _kd(self, d_mag, area_norm):
        k = self.kd_base * (1.0 + 1.8 * d_mag) / (1.0 + 7.0 * area_norm)
        return max(self.kd_min, min(self.kd_max, k))

    def _ki(self, area_norm):
        return self.ki_base / (1.0 + 12.0 * area_norm)

    def _adapt(self, err):
        self._err_buf.append(err)
        if len(self._err_buf) > 20:
            self._err_buf.pop(0)
        if len(self._err_buf) < 8:
            return
        recent = self._err_buf[-8:]
        sign_changes = sum(1 for i in range(1, len(recent))
                           if recent[i] * recent[i - 1] < 0)
        if sign_changes >= 5:
            self.kp_base = max(self.kp_min, self.kp_base * (1.0 - self.adapt_rate))
            self.kd_base = min(self.kd_max, self.kd_base * (1.0 + self.adapt_rate * 0.5))
        elif all(abs(e) > 0.6 for e in recent):
            self.kp_base = min(self.kp_max, self.kp_base * (1.0 + self.adapt_rate * 0.4))

    def update(self, err, dt, area_norm=0.0, max_integral=MAX_INTEGRAL):
        dt = max(dt, 0.01)
        d_err = (err - self.prev_err) / dt
        self.integral = max(-max_integral, min(max_integral, self.integral + err * dt))
        kp = self._kp(abs(err), area_norm)
        ki = self._ki(area_norm)
        kd = self._kd(abs(d_err), area_norm)
        self._adapt(err)
        output = kp * err + ki * self.integral + kd * d_err
        self.prev_err = err
        return output, kp, ki, kd

    def reset(self, prev_err=0.0):
        self.integral = 0.0
        self.prev_err = prev_err
        self._err_buf.clear()


# =============================================================================
#  Node
# =============================================================================

class DroneVisionNode(Node):
    def __init__(self):
        super().__init__('drone_vision_node')
        self.bridge = CvBridge()
        # depth=1 + BEST_EFFORT: берём только последний кадр.
        # depth=10 (дефолт) во время 2-секундного run_startup_sequence накапливал
        # ~60 устаревших кадров — они обрабатывались подряд после spin(), давая
        # видимую задержку старта реакции.
        _qos_cam = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
        )
        self.subscription = self.create_subscription(
            Image,
            '/world/iris_runway/model/iris_with_gimbal/model/gimbal/link/pitch_link/sensor/camera/image',
            self.image_callback,
            _qos_cam,
        )
        self.uart = MAVLinkUART()
        self.frame_size_logged = False
        self.last_time = time.time()

        self.pid_x = AdaptivePIDController(
            kp=PID_KP, ki=PID_KI, kd=PID_KD,
            kp_bounds=PID_KP_BOUNDS, kd_bounds=PID_KD_BOUNDS,
            adapt_rate=PID_ADAPT_RATE,
        )
        self.adaptive_gains = (PID_KP, PID_KI, PID_KD)

        self.state        = SEEK
        self.track_frames = 0
        self.last_yaw_dir = 1    # +1=вправо, -1=влево: направление вращения в SEEK
        self.post_miss    = False  # True после первого промаха → вращаемся в SEEK
        self.target_alt   = None
        self.center_x_offset = 0.0  # turn-direction lead: effective center = center + offset

        # Предиктор позиции цели при кратковременном срыве детекции (пропеллеры)
        self.lost_frames    = 0
        self.last_err_x     = 0.0
        self.last_err_y     = 0.0
        self.last_area_norm = 0.001
        self.vel_err_x      = 0.0   # скорость цели в кадре, ед/с
        self.vel_err_y      = 0.0

        # Телеметрия MAVLink
        self.vx_world  = 0.0   # м/с, Север (NED)
        self.vy_world  = 0.0   # м/с, Восток (NED)
        self.v_forward = 0.0   # проекция на heading (для лога)
        self.drone_yaw = 0.0
        self.current_alt = 8.0
        self.alpha_v   = 0.55
        self.alt_integral = 0.0  # I-накопитель для PI-регулятора высоты

        self.prev_rc = [1500, SEEK_PITCH, HOVER_THROTTLE, 1500]

        self.lower_red1    = np.array([0,   100, 100])
        self.upper_red1    = np.array([10,  255, 255])
        self.lower_red2    = np.array([160, 100, 100])
        self.upper_red2    = np.array([180, 255, 255])
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        self.create_timer(0.02, self._poll_mavlink)

    # ------------------------------------------------------------------ #
    #  MAVLink polling 50 Hz                                              #
    # ------------------------------------------------------------------ #

    def _poll_mavlink(self):
        # Дренируем весь буфер за один вызов — иначе при накоплении сообщений
        # обрабатываем устаревшие данные с лагом в десятки миллисекунд
        for _ in range(20):
            msg = self.uart.master.recv_match(blocking=False)
            if msg is None:
                break
            mtype = msg.get_type()
            if mtype == 'ATTITUDE':
                self.drone_yaw = msg.yaw
            elif mtype == 'GLOBAL_POSITION_INT':
                self.current_alt = msg.relative_alt / 1000.0
                vx = msg.vx / 100.0
                vy = msg.vy / 100.0
                self.vx_world  = self.alpha_v * vx + (1.0 - self.alpha_v) * self.vx_world
                self.vy_world  = self.alpha_v * vy + (1.0 - self.alpha_v) * self.vy_world
                self.v_forward = (self.vx_world * np.cos(self.drone_yaw)
                                  + self.vy_world * np.sin(self.drone_yaw))
                # PI: интегрируем ошибку высоты на каждом GPS-сообщении (dt≈0.02 с)
                if self.target_alt is not None:
                    alt_err = self.target_alt - self.current_alt
                    self.alt_integral = max(-15.0, min(15.0,
                                           self.alt_integral + alt_err * 0.02))

    # ------------------------------------------------------------------ #
    #  Startup sequence                                                   #
    # ------------------------------------------------------------------ #

    def run_startup_sequence(self):
        self.get_logger().info("=== MAVLink Startup ===")
        m = self.uart.master

        # 1. Режим GUIDED
        m.mav.command_long_send(
            self.uart.target_system, self.uart.target_component,
            mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
            mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 4, 0, 0, 0, 0, 0
        )
        time.sleep(1.0)
        self.get_logger().info("Mode → GUIDED")

        # 2. Arm
        m.mav.command_long_send(
            self.uart.target_system, self.uart.target_component,
            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0,
            1, 0, 0, 0, 0, 0, 0
        )
        time.sleep(1.0)
        self.get_logger().info("Motors ARMED")

        # 3. Takeoff 5m
        m.mav.command_long_send(
            self.uart.target_system, self.uart.target_component,
            mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0,
            0, 0, 0, 0, 0, 0, 8.0
        )
        self.get_logger().info("Takeoff 8m — ждём высоты...")
        while True:
            msg = m.recv_match(type='GLOBAL_POSITION_INT', blocking=False)
            if msg and msg.relative_alt / 1000.0 >= 7.5:
                break
            time.sleep(0.05)
        self.get_logger().info("Высота достигнута")
        self.target_alt   = self.current_alt   # фиксируем высоту взлёта
        self.alt_integral = 0.0                # I-накопитель стартует чистым

        # 4. RC ch3 = 1500 (throttle neutral перед переключением)
        m.mav.rc_channels_override_send(
            self.uart.target_system, self.uart.target_component,
            1500, 1500, 1500, 1500, 65535, 65535, 65535, 65535
        )
        time.sleep(0.3)

        # 5. Режим STABILIZE
        m.mav.command_long_send(
            self.uart.target_system, self.uart.target_component,
            mavutil.mavlink.MAV_CMD_DO_SET_MODE, 0,
            mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 0, 0, 0, 0, 0, 0
        )
        time.sleep(0.5)
        self.get_logger().info("Mode → STABILIZE. Vision control active.")

    # ------------------------------------------------------------------ #
    #  Detection                                                          #
    # ------------------------------------------------------------------ #

    def detect_objects(self, cv_image):
        hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, self.lower_red1, self.upper_red1),
            cv2.inRange(hsv, self.lower_red2, self.upper_red2),
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._morph_kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        objects = []
        for cnt in contours:
            if cv2.contourArea(cnt) > 25:
                x, y, w, h = cv2.boundingRect(cnt)
                objects.append({'rect': (x, y, w, h), 'confidence': 1.0, 'classid': 0})
        objects.sort(key=lambda o: o['rect'][2] * o['rect'][3], reverse=True)
        return objects

    # ------------------------------------------------------------------ #
    #  Helpers                                                            #
    # ------------------------------------------------------------------ #

    def _compute_err(self, rect, width, height):
        x, y, w, h = rect
        cx, cy = x + w / 2, y + h / 2
        err_x = (cx - width / 2) / (width / 2.0)
        err_y = (height / 2 - cy) / (height / 2.0)
        return max(-1.0, min(1.0, err_x)), err_y, (w * h) / (width * height)

    def _alt_correction(self):
        """PI-регулятор по GPS высоте. Возвращает поправку к throttle."""
        if self.target_alt is None:
            return 0
        err = self.target_alt - self.current_alt
        p = int(KP_ALT * err) if abs(err) >= ALT_DEADBAND else 0
        i = int(KI_ALT * self.alt_integral)
        return max(-250, min(250, p + i))

    def _throttle_for_pitch(self, pitch_rc, err_y=0.0, roll_rc=1500, extra=0):
        """Газ = feedforward по суммарному крену (pitch+roll) + визуальная вертикаль + коррекция высоты GPS."""
        pitch_rad = np.radians(abs((pitch_rc - 1500) / 400.0 * 60.0))
        roll_rad  = np.radians(abs((roll_rc  - 1500) / 400.0 * 60.0))
        cos_total = np.cos(pitch_rad) * np.cos(roll_rad)
        ff   = int(HOVER_THROTTLE / max(cos_total, 0.5))
        vert = max(-150, min(150, int(KP_THROTTLE * err_y*0.9)))
        alt  = self._alt_correction()
        return max(1100, min(1950, ff + vert + alt + extra))

    # ------------------------------------------------------------------ #
    #  Image callback — машина состояний                                  #
    # ------------------------------------------------------------------ #

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().error(f'Image decode: {e}')
            return

        if not self.frame_size_logged:
            self.get_logger().info(f"Frame: {cv_image.shape}")
            self.frame_size_logged = True

        height, width = cv_image.shape[:2]
        objects = self.detect_objects(cv_image)
        v_world = np.hypot(self.vx_world, self.vy_world)

        current_time = time.time()
        dt = max(current_time - self.last_time, 0.01)
        self.last_time = current_time

        cx_f, cy_f = width // 2, height // 2
        cv2.drawMarker(cv_image, (cx_f, cy_f), (255, 255, 0),
                       markerType=cv2.MARKER_CROSS, markerSize=10, thickness=1)

        if objects:
            err_x, err_y, area_norm = self._compute_err(objects[0]['rect'], width, height)
            if self.lost_frames == 0:
                self.vel_err_x = (PRED_VEL_ALPHA * (err_x - self.last_err_x) / dt
                                  + (1.0 - PRED_VEL_ALPHA) * self.vel_err_x)
                self.vel_err_y = (PRED_VEL_ALPHA * (err_y - self.last_err_y) / dt
                                  + (1.0 - PRED_VEL_ALPHA) * self.vel_err_y)
            else:
                # Переобнаружение после пропуска — старая скорость устарела, сбрасываем
                self.vel_err_x = 0.0
                self.vel_err_y = 0.0
            self.last_err_x     = err_x
            self.last_err_y     = err_y
            self.last_area_norm = area_norm
            self.lost_frames    = 0

            # В CENTER смещаем эффективный центр в направлении поворота — PID останавливается
            # чуть раньше, инерция + сглаживание RC докатывают дрон до истинного центра
            err_x_pid = (err_x - self.center_x_offset) if self.state == CENTER else err_x
            lateral_f, kp, ki, kd = self.pid_x.update(err_x_pid, dt, area_norm, MAX_INTEGRAL)
            self.adaptive_gains = (kp, ki, kd)
            lateral  = int(lateral_f)

            # ---- Переходы состояний --------------------------------- #

            # SEEK: накапливаем подтверждающие кадры → CENTER
            if self.state == SEEK:
                self.track_frames += 1
                if self.track_frames >= MIN_DETECT_FRAMES:
                    self.track_frames = 0
                    self.center_x_offset = TURN_LEAD_OFFSET * self.last_yaw_dir
                    self.pid_x.reset(prev_err=err_x - self.center_x_offset)
                    self.prev_rc[3] = 1500   # нейтраль yaw — гасим инерцию вращения из SEEK
                    self.state = CENTER
                    self.get_logger().info(
                        f"SEEK → CENTER  off={self.center_x_offset:+.2f} Vw={v_world:.2f} m/s")

            if self.state == CENTER:
                if abs(err_x_pid) < CENTER_THRESH:
                    self.center_x_offset = 0.0
                    self.state = CHASE
                    self.get_logger().info(f"CENTER → CHASE  err_x={err_x:.3f}")

            # Запоминаем направление последнего доворота для SEEK-вращения
            if self.state in (CENTER, CHASE) and lateral != 0:
                self.last_yaw_dir = 1 if lateral > 0 else -1

            # ---- RC по текущему состоянию --------------------------- #

            if self.state == SEEK:
                roll  = 1500
                if self.post_miss and self.track_frames == 0:
                    yaw   = max(1200, min(1800, 1500 + SEEK_YAW_RATE * self.last_yaw_dir))
                    label = (f"SEEK  yaw:{'R' if self.last_yaw_dir > 0 else 'L'}  "
                             f"conf:{self.track_frames}/{MIN_DETECT_FRAMES}")
                else:
                    yaw   = 1500
                    label = f"SEEK→  conf:{self.track_frames}/{MIN_DETECT_FRAMES}"
                pitch  = SEEK_PITCH
                thr    = self._throttle_for_pitch(pitch)
                alphas = ALPHA_SEEK
                color  = (200, 200, 0)

            elif self.state == CENTER:
                roll   = max(1100, min(1800, 1500 + lateral))
                yaw    = max(1200, min(1800, 1500 + lateral))
                pitch  = HOVER_PITCH
                thr    = self._throttle_for_pitch(pitch, err_y)
                alphas = ALPHA_CENTER
                label  = f"CENTER  eX:{err_x:.3f}"
                color  = (255, 165, 0)

            elif self.state == CHASE:
                if self.target_alt is not None:
                    self.target_alt = max(0.3, self.target_alt + err_y * CHASE_DESCENT_RATE * dt)
                roll   = max(1100, min(1800, 1500 + lateral))
                yaw_out = int(YAW_CHASE_KP * err_x + YAW_CHASE_KD * self.vel_err_x)
                yaw    = max(1200, min(1800, 1500 + yaw_out))
                pitch  = CHASE_PITCH
                thr    = self._throttle_for_pitch(pitch, err_y)*0.9
                alphas = ALPHA_CHASE
                label  = f"CHASE  A:{area_norm:.3f}  Vw:{v_world:.1f}  Zt:{self.target_alt:.1f}"
                color  = (0, 255, 0)

            else:
                roll, yaw = 1500, 1500
                pitch  = SEEK_PITCH
                thr    = self._throttle_for_pitch(pitch)
                alphas = ALPHA_SEEK
                label  = "???"
                color  = (128, 128, 128)

            rc = [roll, pitch, thr, yaw]

            # Отрисовка
            x, y, w, h = objects[0]['rect']
            obj_cx, obj_cy = int(x + w / 2), int(y + h / 2)
            cv2.rectangle(cv_image, (x, y), (x + w, y + h), color, 2)
            cv2.drawMarker(cv_image, (obj_cx, obj_cy), (0, 255, 255),
                           markerType=cv2.MARKER_TILTED_CROSS, markerSize=20, thickness=1)
            cv2.line(cv_image, (cx_f, cy_f), (obj_cx, obj_cy), (0, 255, 255), 1)
            cv2.putText(cv_image, label, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 1)
            kp_d, ki_d, kd_d = self.adaptive_gains
            cv2.putText(cv_image,
                        f"Kp:{kp_d:.0f} Ki:{ki_d:.1f} Kd:{kd_d:.2f}  "
                        f"Alt:{self.current_alt:.1f}/{self.target_alt or 0:.1f}m",
                        (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 180), 1)
            yaw_out_d = int(YAW_CHASE_KP * err_x + YAW_CHASE_KD * self.vel_err_x) if self.state == CHASE else 0
            cv2.putText(cv_image,
                        f"eX:{err_x:+.3f}  eY:{err_y:+.3f}  "
                        f"roll:{1500+lateral}  yaw:{1500+yaw_out_d}",
                        (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (100, 220, 255), 1)

        elif self.state != SEEK and self.lost_frames < MAX_LOST_FRAMES:
            # Кратковременный срыв детекции — держим последнюю позицию, скорость затухает
            self.lost_frames += 1
            self.vel_err_x *= 0.70   # ~0.08 от исходного за 7 кадров
            self.vel_err_y *= 0.70
            err_x     = self.last_err_x   # не дрейфуем — держим последнее известное
            err_y     = self.last_err_y
            area_norm = self.last_area_norm

            err_x_pid = (err_x - self.center_x_offset) if self.state == CENTER else err_x
            lateral_f, kp, ki, kd = self.pid_x.update(err_x_pid, dt, area_norm, MAX_INTEGRAL)
            self.adaptive_gains = (kp, ki, kd)
            lateral  = int(lateral_f)

            if lateral != 0:
                self.last_yaw_dir = 1 if lateral > 0 else -1

            if self.state == CENTER:
                roll   = max(1100, min(1800, 1500 + lateral))
                yaw    = max(1200, min(1800, 1500 + lateral))
                pitch  = HOVER_PITCH
                thr    = self._throttle_for_pitch(pitch, err_y)
                alphas = ALPHA_CENTER
            elif self.state == CHASE:
                if self.target_alt is not None:
                    self.target_alt = max(0.3, self.target_alt + err_y * CHASE_DESCENT_RATE * dt)
                roll   = max(1100, min(1800, 1500 + lateral))
                yaw_out = int(YAW_CHASE_KP * err_x + YAW_CHASE_KD * self.vel_err_x)
                yaw    = max(1200, min(1800, 1500 + yaw_out))
                pitch  = CHASE_PITCH
                thr    = self._throttle_for_pitch(pitch, err_y)
                alphas = ALPHA_CHASE
            else:
                roll, yaw = 1500, 1500
                pitch  = SEEK_PITCH
                thr    = self._throttle_for_pitch(pitch)
                alphas = ALPHA_SEEK

            rc = [roll, pitch, thr, yaw]
            cv2.putText(cv_image,
                        f"PRED {self.lost_frames}/{MAX_LOST_FRAMES}  "
                        f"eX:{err_x:.2f}  Vw:{v_world:.1f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 165, 255), 1)

        else:
            # Цель потеряна окончательно — сразу вращаемся в поиске
            if self.state != SEEK:
                self.pid_x.reset()
                self.target_alt   = self.current_alt
                self.alt_integral = 0.0
                self.center_x_offset = 0.0
                self.post_miss    = True
                self.get_logger().info(f"{self.state} → SEEK  yaw_dir={self.last_yaw_dir:+d}")
                self.state = SEEK

            self.track_frames = 0
            self.lost_frames  = 0
            self.vel_err_x    = 0.0
            self.vel_err_y    = 0.0

            roll  = 1500
            if self.post_miss:
                yaw   = max(1200, min(1800, 1500 + SEEK_YAW_RATE * self.last_yaw_dir))
                if self.v_forward > BRAKE_SPEED_MIN:
                    pitch = min(BRAKE_PITCH_MAX, int(1500 + BRAKE_KP * self.v_forward))
                    seek_label = (f"BRAKE  Vf:{self.v_forward:.1f}m/s  p:{pitch}  "
                                  f"yaw:{'R' if self.last_yaw_dir > 0 else 'L'}")
                else:
                    pitch = SEEK_PITCH
                    seek_label = (f"SEEK  yaw:{'R' if self.last_yaw_dir > 0 else 'L'}  "
                                  f"Vw:{v_world:.1f} m/s  Alt:{self.current_alt:.1f} m")
            else:
                yaw   = 1500
                pitch = SEEK_PITCH
                seek_label = f"SEEK  Vw:{v_world:.1f} m/s  Alt:{self.current_alt:.1f} m"
            thr    = self._throttle_for_pitch(pitch)
            alphas = ALPHA_SEEK
            cv2.putText(cv_image, seek_label,
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 80, 255), 1)

            rc = [roll, pitch, thr, yaw]

        self.prev_rc = smooth_rc(self.prev_rc, rc, alphas)
        send_rc(self.uart, self.prev_rc)

        self.get_logger().info(
            f"[{self.state}] r={self.prev_rc[0]} p={self.prev_rc[1]} "
            f"t={self.prev_rc[2]} y={self.prev_rc[3]} | "
            f"Vw={v_world:.2f} Vf={self.v_forward:.2f} "
            f"Alt:{self.current_alt:.2f}/{self.target_alt or 0:.1f} I:{self.alt_integral:.2f}"
        )

        cv2.imshow("Drone Camera", cv_image)
        cv2.waitKey(1)

    def destroy_node(self):
        super().destroy_node()
        cv2.destroyAllWindows()


# =============================================================================
#  Entry point
# =============================================================================

def main(args=None):
    rclpy.init(args=args)
    node = DroneVisionNode()
    node.run_startup_sequence()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
