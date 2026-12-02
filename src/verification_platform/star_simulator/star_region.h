#pragma once

#include <random>
#include <string>

namespace ssim {
enum class FalseStarRegion { Anywhere = 0, Center = 1, Periphery = 2 };

inline const char *star_region_name(FalseStarRegion region) {
  switch (region) {
  case FalseStarRegion::Center:
    return "center";
  case FalseStarRegion::Periphery:
    return "periphery";
  default:
    return "anywhere";
  }
}

inline bool parse_star_region(const std::string &name,
                              FalseStarRegion &region) {
  if (name == "anywhere") {
    region = FalseStarRegion::Anywhere;
    return true;
  }
  if (name == "center") {
    region = FalseStarRegion::Center;
    return true;
  }
  if (name == "periphery") {
    region = FalseStarRegion::Periphery;
    return true;
  }

  return false;
}

constexpr double kDefaultFalseStarRegionSize = 0.7071067811865476;

struct CentralRect {
  double x0, y0, x1, y1;
};

inline CentralRect central_rect(
  double width, double height,
  double fraction = kDefaultFalseStarRegionSize) {
  if (fraction < 0.0)
    fraction = 0.0;
  if (fraction > 1.0)
    fraction = 1.0;
  const double half_w = 0.5 * fraction * width;
  const double half_h = 0.5 * fraction * height;
  return {0.5 * width - half_w, 0.5 * height - half_h,
          0.5 * width + half_w, 0.5 * height + half_h};
}

template <class URNG>
inline void sample_false_star_position(URNG &rng, double width, double height,
                                       FalseStarRegion region, double fraction,
                                       double &x, double &y) {
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  if (fraction < 0.0)
    fraction = 0.0;
  if (fraction > 1.0)
    fraction = 1.0;
  const CentralRect rect = central_rect(width, height, fraction);

  if (region == FalseStarRegion::Center && rect.x1 > rect.x0 &&
      rect.y1 > rect.y0) {
    x = rect.x0 + u01(rng) * (rect.x1 - rect.x0);
    y = rect.y0 + u01(rng) * (rect.y1 - rect.y0);
    return;
  }

  if (region == FalseStarRegion::Periphery) {
    const double mid_h = rect.y1 - rect.y0;
    const double a_top = width * rect.y0;
    const double a_bot = width * (height - rect.y1);
    const double a_left = rect.x0 * mid_h;
    const double a_right = (width - rect.x1) * mid_h;
    const double total = a_top + a_bot + a_left + a_right;

    if (total > 0.0) {
      double pick = u01(rng) * total;
      if (pick < a_top) {
        x = u01(rng) * width;
        y = u01(rng) * rect.y0;
      } else if ((pick -= a_top) < a_bot) {
        x = u01(rng) * width;
        y = rect.y1 + u01(rng) * (height - rect.y1);
      } else if ((pick -= a_bot) < a_left) {
        x = u01(rng) * rect.x0;
        y = rect.y0 + u01(rng) * mid_h;
      } else {
        x = rect.x1 + u01(rng) * (width - rect.x1);
        y = rect.y0 + u01(rng) * mid_h;
      }

      return;
    }
  }

  x = u01(rng) * width;
  y = u01(rng) * height;
}
} // namespace ssim