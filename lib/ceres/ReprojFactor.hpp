#pragma once
#include "ResidualBlock.hpp"
#include "camera/CameraGeometry.hpp"

namespace cartesian {

/** Reprojection Error */
class ReprojFactor : public ResidualBlock {
private:
  std::shared_ptr<CameraGeometry> camera_geometry_;
  Vec2 z_;
  Mat2 covar_;
  Mat2 info_;
  Mat2 sqrt_info_;
  mutable bool valid_ = true;
  mutable Vec2 residuals_;

public:
  /** Constructor **/
  ReprojFactor(const std::shared_ptr<CameraGeometry> &camera_geometry,
              const std::vector<double *> &param_ptrs,
              const std::vector<ParamBlock::Type> &param_types,
              const Vec2 &z,
              const Mat2 &covar);

  /** Create residual block */
  static std::shared_ptr<ReprojFactor>
  create(const std::shared_ptr<CameraGeometry> &camera,
         double *T_WB,
         double *p_W,
         const Vec2 &z,
         const Mat2 &covar);

  /** Is point reprojection valid? */
  bool valid() const;

  /** Get covariance matrix */
  Mat2 get_covariance_matrix() const;

  /** Get residuals */
  bool get_residuals(Vec2 &r) const;

  /** Get reprojection error */
  bool get_reproj_error(double *error) const;

  /** Evaluate with minimial Jacobians */
  bool eval(double const *const *params,
            double *res,
            double **jacs) const override;
};

} // namespace cartesian
