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
        if (dt < 0.0) dt = 0.0;

        // state prediction: position += velocity * dt
        position = position + velocity * dt;

        // P = F * P * F^T + Q
        double dt2 = dt * dt;
        double dt3 = dt2 * dt;
        double dt4 = dt3 * dt;

        double new_p00 = p00 + dt * (p01 + p10) + dt2 * p11 + process_noise * dt4 / 4.0;
        double new_p01 = p01 + dt * p11 + process_noise * dt3 / 2.0;
        double new_p10 = p10 + dt * p11 + process_noise * dt3 / 2.0;
        double new_p11 = p11 + process_noise * dt2;

        p00 = new_p00;
        p01 = new_p01;
        p10 = new_p10;
        p11 = new_p11;
    }

    void KalmanTracker::AxisFilter::update(double measured_position, double measurement_noise)
    {
        double residual = measured_position - position;

        // S = H * P * H^T + R = p00 + measurement_noise
        double S = p00 + measurement_noise;
        if (S <= 0.0) return;

        // K = P * H^T / S
        double k0 = p00 / S;
        double k1 = p10 / S;

        // state update
        position = position + k0 * residual;
        velocity = velocity + k1 * residual;

        // P = (I - K * H) * P, save old values first
        double old_p00 = p00;
        double old_p01 = p01;
        p00 = (1.0 - k0) * old_p00;
        p01 = (1.0 - k0) * old_p01;
        p10 = p10 - k1 * old_p00;
        p11 = p11 - k1 * old_p01;
    }

    TrackState KalmanTracker::update(const Vec3 &measurement, double dt)
    {
        if (!tracking_)
        {
            x_.reset(measurement.x);
            y_.reset(measurement.y);
            z_.reset(measurement.z);
            tracking_ = true;
            return stateFromFilters();
        }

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
        if (!tracking_)
        {
            return TrackState{};
        }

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
