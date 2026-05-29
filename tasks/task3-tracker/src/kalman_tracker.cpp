#include "kalman_tracker.hpp"

#include <stdexcept>

namespace hw
{
    KalmanTracker::KalmanTracker() = default;

    bool KalmanTracker::isTracking() const
    {
        return tracking_;
    }

    void KalmanTracker::reset()
    {
        tracking_ = false;
        x_ = AxisFilter{};
        y_ = AxisFilter{};
        z_ = AxisFilter{};
    }

    void KalmanTracker::AxisFilter::reset(double measured_position)
    {
        position = measured_position;
        velocity = 0.0;
        p00 = 1.0;
        p01 = 0.0;
        p10 = 0.0;
        p11 = 1.0;
    }

    void KalmanTracker::AxisFilter::predict(double dt, double process_noise)
    {
        // 匀速模型的卡尔曼预测步。
        if (dt < 0.0)
            dt = 0.0;

        // 状态预测：x = F x，F = [[1, dt], [0, 1]]
        position = position + velocity * dt;
        // velocity 不变。

        // 协方差预测：P = F P F^T + Q
        // 先算 F P：
        //   FP00 = p00 + dt*p10,  FP01 = p01 + dt*p11
        //   FP10 = p10,           FP11 = p11
        const double fp00 = p00 + dt * p10;
        const double fp01 = p01 + dt * p11;
        const double fp10 = p10;
        const double fp11 = p11;
        // 再算 (F P) F^T：
        double np00 = fp00 + dt * fp01;
        double np01 = fp01;
        double np10 = fp10 + dt * fp11;
        double np11 = fp11;

        // 过程噪声 Q（连续白噪声加速度模型离散化）。
        const double dt2 = dt * dt;
        const double dt3 = dt2 * dt;
        const double dt4 = dt2 * dt2;
        np00 += process_noise * (dt4 / 4.0);
        np01 += process_noise * (dt3 / 2.0);
        np10 += process_noise * (dt3 / 2.0);
        np11 += process_noise * dt2;

        p00 = np00;
        p01 = np01;
        p10 = np10;
        p11 = np11;
    }

    void KalmanTracker::AxisFilter::update(double measured_position, double measurement_noise)
    {
        // 一维位置量测更新步。H = [1, 0]。
        const double residual = measured_position - position;
        const double s = p00 + measurement_noise;  // S = H P H^T + R
        if (s <= 0.0)
            return;  // 数值异常，跳过更新

        // 卡尔曼增益 K = P H^T / S = [p00/s, p10/s]
        const double k0 = p00 / s;
        const double k1 = p10 / s;

        position = position + k0 * residual;
        velocity = velocity + k1 * residual;

        // 协方差更新 P = (I - K H) P。K H = [[k0, 0], [k1, 0]]
        // (I - K H) = [[1 - k0, 0], [-k1, 1]]
        const double np00 = (1.0 - k0) * p00;
        const double np01 = (1.0 - k0) * p01;
        const double np10 = -k1 * p00 + p10;
        const double np11 = -k1 * p01 + p11;

        p00 = np00;
        p01 = np01;
        p10 = np10;
        p11 = np11;
    }

    TrackState KalmanTracker::update(const Vec3 &measurement, double dt)
    {
        // 用一帧三维量测更新跟踪状态。
        if (!tracking_)
        {
            // 首帧：用量测初始化三个轴的滤波器，速度置零，激活跟踪。
            x_.reset(measurement.x);
            y_.reset(measurement.y);
            z_.reset(measurement.z);
            tracking_ = true;
            return stateFromFilters();
        }

        // 先预测，再用各轴量测更新。
        x_.predict(dt, process_noise_);
        y_.predict(dt, process_noise_);
        z_.predict(dt, process_noise_);

        x_.update(measurement.x, measurement_noise_);
        y_.update(measurement.y, measurement_noise_);
        z_.update(measurement.z, measurement_noise_);

        return stateFromFilters();
    }

    TrackState KalmanTracker::predict(double dt)
    {
        // 丢帧时纯预测目标状态。
        if (!tracking_)
            return TrackState{};  // 未跟踪，返回默认（tracking=false）

        x_.predict(dt, process_noise_);
        y_.predict(dt, process_noise_);
        z_.predict(dt, process_noise_);

        return stateFromFilters();
    }

    TrackState KalmanTracker::stateFromFilters() const
    {
        return {
            true,
            {x_.position, y_.position, z_.position},
            {x_.velocity, y_.velocity, z_.velocity},
        };
    }
} // namespace hw
