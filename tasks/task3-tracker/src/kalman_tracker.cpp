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
        if (dt < 0.0)
        {
            dt = 0.0;
        }

        position += velocity * dt;

        const double dt2 = dt * dt;
        const double dt3 = dt2 * dt;
        const double dt4 = dt3 * dt;

        const double q00 = process_noise * dt4 / 4.0;
        const double q01 = process_noise * dt3 / 2.0;
        const double q11 = process_noise * dt2;

        const double old_p00 = p00;
        const double old_p01 = p01;
        const double old_p10 = p10;
        const double old_p11 = p11;

        p00 = old_p00 + dt * (old_p10 + old_p01) + dt2 * old_p11 + q00;
        p01 = old_p01 + dt * old_p11 + q01;
        p10 = old_p10 + dt * old_p11 + q01;
        p11 = old_p11 + q11;
    }

    void KalmanTracker::AxisFilter::update(double measured_position, double measurement_noise)
    {
        const double residual = measured_position - position;
        const double s = p00 + measurement_noise;
        if (s <= 0.0)
        {
            return;
        }

        const double k0 = p00 / s;
        const double k1 = p10 / s;

        const double old_p00 = p00;
        const double old_p01 = p01;
        const double old_p10 = p10;
        const double old_p11 = p11;

        position += k0 * residual;
        velocity += k1 * residual;

        p00 = old_p00 - k0 * old_p00;
        p01 = old_p01 - k0 * old_p01;
        p10 = old_p10 - k1 * old_p00;
        p11 = old_p11 - k1 * old_p01;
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
