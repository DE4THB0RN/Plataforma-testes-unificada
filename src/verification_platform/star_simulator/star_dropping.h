#ifndef STAR_DROPPING_H
#define STAR_DROPPING_H

#include <algorithm>
#include <cstddef>
#include <random>
#include <vector>

namespace ssim {

template <class T, class URNG>
int drop_random_stars(std::vector<T> &stars, int requested,
                      std::size_t minimum_remaining, URNG &rng) {
  const std::size_t available =
      stars.size() > minimum_remaining ? stars.size() - minimum_remaining : 0;
  const std::size_t count = std::min<std::size_t>(
      static_cast<std::size_t>(std::max(0, requested)), available);

  for (std::size_t dropped = 0; dropped < count; ++dropped) {
    std::uniform_int_distribution<std::size_t> choose(0, stars.size() - 1);
    stars.erase(stars.begin() + choose(rng));
  }
  return static_cast<int>(count);
}

} // namespace ssim

#endif // STAR_DROPPING_H
