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
        // TODO(student): Implement the constant-velocity Kalman predict step.
        // dt = max(dt, 0)
        // position = position + velocity * dt
        // F = [[1, dt],
        //      [0, 1]]
        // Q = process_noise * [[dt^4 / 4, dt^3 / 2],
        //                      [dt^3 / 2, dt^2]]
        // P = F * P * F^T + Q
        // store the updated position, velocity, and covariance
        dt = std::max(dt, 0.0);
        position += velocity * dt;
        double F[2][2] = {{1, dt}, {0, 1}};
        double Q[2][2] = {{dt*dt*dt*dt*process_noise / 4, dt*dt*dt * process_noise / 2}, 
                          {dt*dt*dt * process_noise / 2 , dt*dt * process_noise}};
        double P[2][2] = {{p00, p01}, {p10, p11}};
        double FP[2][2] = {{F[0][0]*P[0][0] + F[0][1]*P[1][0], F[0][0]*P[0][1] + F[0][1]*P[1][1]},
                       {F[1][0]*P[0][0] + F[1][1]*P[1][0], F[1][0]*P[0][1] + F[1][1]*P[1][1]}};
        double FPFt[2][2] = {{FP[0][0]*F[0][0] + FP[0][1]*F[0][1], FP[0][0]*F[1][0] + FP[0][1]*F[1][1]},
                             {FP[1][0]*F[0][0] + FP[1][1]*F[0][1], FP[1][0]*F[1][0] + FP[1][1]*F[1][1]}};
        for (int i = 0; i < 2; ++i)
        {
            for (int j = 0; j < 2; ++j)
            {
                P[i][j] = FPFt[i][j] + Q[i][j];
            }
        }
        p00 = P[0][0];
        p01 = P[0][1];
        p10 = P[1][0];
        p11 = P[1][1];
    }

    void KalmanTracker::AxisFilter::update(double measured_position, double measurement_noise)
    {
        // TODO(student): Implement the 1D position measurement update step.
        // residual = measured_position - position
        // H = [1, 0]
        // S = H * P * H^T + measurement_noise
        // if S is not positive:
        //     return without updating
        // K = P * H^T / S
        // position = position + K[0] * residual
        // velocity = velocity + K[1] * residual
        // P = (I - K * H) * P
        double residual = measured_position - position;
        double H[2] = {1, 0};
        double S = H[0]*p00*H[0] + H[0]*p01*H[1] + H[1]*p10*H[0] + H[1]*p11*H[1] + measurement_noise;
        if (S <= 0)
        {
            return;
        } 
        double K[2] = {(p00*H[0] + p01*H[1]) / S, (p10*H[0] + p11*H[1]) / S};
        position += K[0] * residual;
        velocity += K[1] * residual;
        // Update covariance matrix
        double I[2][2] = {{1, 0}, {0, 1}};
        double KH[2][2] = {{K[0]*H[0], K[0]*H[1]}, {K[1]*H[0], K[1]*H[1]}};
        double IKH[2][2] = {{I[0][0] - KH[0][0], I[0][1] - KH[0][1]}, {I[1][0] - KH[1][0], I[1][1] - KH[1][1]}};
        double P_new[2][2] = {{IKH[0][0]*p00 + IKH[0][1]*p10, IKH[0][0]*p01 + IKH[0][1]*p11},
                              {IKH[1][0]*p00 + IKH[1][1]*p10, IKH[1][0]*p01 + IKH[1][1]*p11}};
        p00 = P_new[0][0];
        p01 = P_new[0][1];
        p10 = P_new[1][0];
        p11 = P_new[1][1];
    }

    TrackState KalmanTracker::update(const Vec3 &measurement, double dt)
    {
        // TODO(student): Update tracker state from one measured 3D point.
        // if tracker is not initialized:
        //     initialize x, y, z filters with measurement components
        //     set all velocities to zero
        //     mark tracker as active
        //     return current state
        // predict each axis filter using dt
        // update each axis filter with its measured coordinate
        // return position, velocity, and tracking flag
        if (!tracking_)
        {
            x_.reset(measurement.x);
            y_.reset(measurement.y);
            z_.reset(measurement.z);
            tracking_ = true;
            return stateFromFilters();
        }
        predict(dt);
        x_.update(measurement.x, measurement_noise_);
        y_.update(measurement.y, measurement_noise_);
        z_.update(measurement.z, measurement_noise_);
        return stateFromFilters();
    }

    TrackState KalmanTracker::predict(double dt)
    {
        // TODO(student): Predict target state when a detection is missing.
        // if tracker is not active:
        //     return a non-tracking state
        // predict x, y, z filters with dt
        // return predicted position and velocity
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
