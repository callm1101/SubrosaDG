/**
 * @file CommandLine.cpp
 * @brief The header file of SubrosaDG command line output.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com | Chenyu.Bao, bcynuaa@163.com
 * @date 2023-12-06
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2026 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_COMMAND_LINE_CPP_
#define SUBROSA_DG_COMMAND_LINE_CPP_

#include <gmsh.h>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <inplace_vector>
#include <iostream>
#include <iterator>
#include <magic_enum/magic_enum.hpp>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <print>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <sycl/sycl.hpp>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include "Cmake.cpp"
#include "Solver/TimeIntegration.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Constant.cpp"
#include "Utils/Enum.cpp"
#include "View/TerminalCanvas.cpp"

namespace SubrosaDG {

template <typename SimulationControl>
[[nodiscard]] constexpr std::string_view getConservedVariableName(const int index) {
  constexpr std::array<std::string_view, 4> kNames{"rho", "rho*u", "rho*v", "rho*w"};
  if (index <= SimulationControl::kDimension) {
    return kNames[static_cast<Usize>(index)];
  }
  if constexpr (IsCompressible<SimulationControl::kEquationModel>) {
    return "rho*E";
  } else if constexpr (IsIncompressible<SimulationControl::kEquationModel>) {
    return "rho*e";
  } else {
    static_assert(false, "Unsupported EquationModelEnum.");
  }
}

template <typename SimulationControl>
[[nodiscard]] constexpr RgbColor getConservedVariableRgb(const int index) {
  if (index == 0) {
    return TerminalPalette::kVarRho;
  }
  if (index == 1) {
    return TerminalPalette::kVarRhoU;
  }
  if (index == 2 && index <= SimulationControl::kDimension) {
    return TerminalPalette::kVarRhoV;
  }
  if (index == 3 && index <= SimulationControl::kDimension) {
    return TerminalPalette::kVarRhoW;
  }
  return TerminalPalette::kVarEnergy;
}

template <typename SimulationControl>
[[nodiscard]] constexpr std::string_view getEquationModelShortName() {
  if constexpr (SimulationControl::kEquationModel == EquationModelEnum::CompressibleEuler) {
    return "CEuler";
  } else if constexpr (SimulationControl::kEquationModel == EquationModelEnum::CompressibleNS) {
    return "CNS";
  } else if constexpr (SimulationControl::kEquationModel == EquationModelEnum::IncompressibleEuler) {
    return "IncEuler";
  } else if constexpr (SimulationControl::kEquationModel == EquationModelEnum::IncompressibleNS) {
    return "IncNS";
  } else if constexpr (SimulationControl::kEquationModel == EquationModelEnum::CompressibleRANS) {
    return "CRANS";
  } else {
    return magic_enum::enum_name(SimulationControl::kEquationModel);
  }
}

template <typename SimulationControl>
[[nodiscard]] constexpr std::string_view getConvectiveFluxShortName() {
  if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::LaxFriedrichs) {
    return "LF";
  } else if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::HLLC) {
    return "HLLC";
  } else if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::Roe) {
    return "Roe";
  } else if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::Central) {
    return "Central";
  } else if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::TRRS) {
    return "TRRS";
  } else {
    return magic_enum::enum_name(SimulationControl::kConvectiveFlux);
  }
}

template <typename SimulationControl>
[[nodiscard]] constexpr std::string_view getViscousFluxShortName() {
  if constexpr (IsNS<SimulationControl::kEquationModel> ||
                SimulationControl::kEquationModel == EquationModelEnum::CompressibleRANS) {
    if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR1) {
      return "BR1";
    } else if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR2) {
      return "BR2";
    }
  }
  return {};
}

template <typename SimulationControl>
[[nodiscard]] constexpr std::string_view getTimeIntegrationShortName() {
  if constexpr (SimulationControl::kTimeIntegration == TimeIntegrationEnum::ForwardEuler) {
    return "FE";
  } else if constexpr (SimulationControl::kTimeIntegration == TimeIntegrationEnum::HeunRK2) {
    return "RK2";
  } else if constexpr (SimulationControl::kTimeIntegration == TimeIntegrationEnum::SSPRK3) {
    return "SSPRK3";
  } else {
    return magic_enum::enum_name(SimulationControl::kTimeIntegration);
  }
}

inline constexpr std::string_view kPrecisionShortName = std::is_same_v<Real, double> ? "f64" : "f32";
inline constexpr std::string_view kPrecisionName = std::is_same_v<Real, double> ? "double" : "float";

[[nodiscard]] inline Real computeSimulationTime(const Real time_start, const Real delta_time, const int iteration_start,
                                                const int step) {
  return time_start + static_cast<Real>(step - iteration_start) * delta_time;
}

[[nodiscard]] inline std::string_view formatNonfiniteValue(const Real value) {
  if (std::isnan(value)) {
    return "nan";
  }
  return (value > 0.0_r) ? "inf" : "-inf";
}

namespace TuiFormat {

[[nodiscard]] constexpr std::string_view buildShortVersion() {
  std::string_view short_version = kSubrosaDGVersionString;
  const std::size_t separator = short_version.find(" - ");
  if (separator != std::string_view::npos) {
    short_version = short_version.substr(0, separator);
  }
  return short_version;
}

[[nodiscard]] inline std::string buildVersionLabel() {
  const std::string_view short_version = TuiFormat::buildShortVersion();
  if (!kSubrosaDGBuildType.empty()) {
    return std::format("{} ({})", short_version, kSubrosaDGBuildType);
  }
  return std::string{short_version};
}

[[nodiscard]] inline std::string buildDeviceName() {
  const std::string raw = kDevice.get_info<sycl::info::device::name>();
  std::string compact;
  compact.reserve(raw.size());
  bool previous_space = true;
  for (const char ch : raw) {
    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
      if (!previous_space) {
        compact.push_back(' ');
        previous_space = true;
      }
    } else {
      compact.push_back(ch);
      previous_space = false;
    }
  }
  if (!compact.empty() && compact.back() == ' ') {
    compact.pop_back();
  }
  return compact;
}

[[nodiscard]] inline std::string shortenPath(const std::filesystem::path& path) {
  if (path.empty()) {
    return "-";
  }
  std::error_code error_code;
  const std::filesystem::path relative = std::filesystem::relative(path, kProjectSourceDirectory, error_code);
  if (!error_code && !relative.empty()) {
    const std::string relative_str = relative.string();
    if (!relative_str.starts_with("..")) {
      return relative_str;
    }
  }
  return path.string();
}

[[nodiscard]] inline std::string truncatePathKeepLeaf(const std::string_view text, const int max_width) {
  if (max_width <= 0) {
    return {};
  }
  if (TerminalLine::utf8DisplayWidth(text) <= max_width) {
    return std::string{text};
  }
  if (max_width <= 3) {
    return std::string{TerminalLine::utf8SuffixByCols(text, max_width)};
  }
  return std::string{".."} + TerminalLine::utf8SuffixByCols(text, max_width - 2);
}

[[nodiscard]] inline std::string extractDirectoryName(const std::filesystem::path& directory) {
  if (directory.empty()) {
    return {};
  }
  std::filesystem::path leaf = directory.filename();
  if (leaf.empty()) {
    leaf = directory.parent_path().filename();
  }
  return leaf.string();
}

[[nodiscard]] inline std::string formatIntWithCommas(const std::int64_t value) {
  const bool negative = value < 0;
  const std::uint64_t magnitude =
      negative ? (0ULL - static_cast<std::uint64_t>(value)) : static_cast<std::uint64_t>(value);
  const std::string digits = std::to_string(magnitude);
  std::string formatted;
  formatted.reserve(digits.size() + digits.size() / 3UZ + (negative ? 1UZ : 0UZ));
  if (negative) {
    formatted.push_back('-');
  }
  const std::size_t len = digits.size();
  for (std::size_t i = 0UZ; i < len; i++) {
    if (i > 0UZ && ((len - i) % 3UZ == 0UZ)) {
      formatted.push_back(',');
    }
    formatted.push_back(digits[i]);
  }
  return formatted;
}

[[nodiscard]] inline std::string formatCompactCount(const std::int64_t value) {
  if (value >= 10000000) {
    return std::format("{:.1f}M", static_cast<double>(value) / 1.0e6);
  }
  if (value >= 1000000) {
    return std::format("{:.2f}M", static_cast<double>(value) / 1.0e6);
  }
  if (value >= 100000) {
    return std::format("{:.0f}k", static_cast<double>(value) / 1.0e3);
  }
  if (value >= 10000) {
    return std::format("{:.1f}k", static_cast<double>(value) / 1.0e3);
  }
  return TuiFormat::formatIntWithCommas(value);
}

[[nodiscard]] inline std::string formatAxisStep(const std::int64_t value) {
  if (value == 0) {
    return "0";
  }
  if (value >= 1000000 && value % 100000 == 0) {
    if (value % 1000000 == 0) {
      return std::format("{}M", value / 1000000);
    }
    return std::format("{:.1f}M", static_cast<double>(value) / 1.0e6);
  }
  if (value >= 1000 && value % 100 == 0) {
    if (value % 1000 == 0) {
      return std::format("{}k", value / 1000);
    }
    return std::format("{:.1f}k", static_cast<double>(value) / 1.0e3);
  }
  return std::to_string(value);
}

[[nodiscard]] inline std::string formatCompactStepTag(const int step) {
  if (step >= 1000000) {
    return std::format("@{:.1f}M", static_cast<double>(step) / 1.0e6);
  }
  if (step >= 100000) {
    return std::format("@{:.0f}k", static_cast<double>(step) / 1.0e3);
  }
  if (step >= 10000) {
    return std::format("@{:.1f}k", static_cast<double>(step) / 1.0e3);
  }
  return std::format("@{}", TuiFormat::formatIntWithCommas(step));
}

[[nodiscard]] inline std::string formatDuration(const double seconds) {
  if (!std::isfinite(seconds) || seconds < 0.0) {
    return "--:--:--";
  }
  const std::int64_t total_seconds = static_cast<std::int64_t>(std::floor(seconds + 0.5));
  return std::format("{:02d}:{:02d}:{:02d}", total_seconds / 3600, (total_seconds % 3600) / 60, total_seconds % 60);
}

[[nodiscard]] inline std::string formatCompactRate(const double rate) {
  if (!std::isfinite(rate) || rate <= 0.0) {
    return "0";
  }
  if (rate >= 100000.0) {
    return std::format("{:.0f}k", rate / 1000.0);
  }
  if (rate >= 1000.0) {
    return std::format("{:.1f}k", rate / 1000.0);
  }
  if (rate >= 100.0) {
    return std::format("{:.0f}", rate);
  }
  if (rate >= 10.0) {
    return std::format("{:.1f}", rate);
  }
  return std::format("{:.2f}", rate);
}

[[nodiscard]] inline std::string formatStepLatency(const double rate_steps_per_sec) {
  if (!std::isfinite(rate_steps_per_sec) || rate_steps_per_sec <= 0.0) {
    return {};
  }
  const double ms = 1000.0 / rate_steps_per_sec;
  if (ms >= 1000.0) {
    return std::format("{:.2f} s/st", ms / 1000.0);
  }
  if (ms >= 10.0) {
    return std::format("{:.1f} ms/st", ms);
  }
  if (ms >= 1.0) {
    return std::format("{:.2f} ms/st", ms);
  }
  return std::format("{:.0f} us/st", ms * 1000.0);
}

[[nodiscard]] inline std::string formatDofRate(const double dof_per_second) {
  if (!std::isfinite(dof_per_second) || dof_per_second <= 0.0) {
    return {};
  }
  if (dof_per_second >= 1.0e9) {
    return std::format("{:.2f} GDOF/s", dof_per_second / 1.0e9);
  }
  if (dof_per_second >= 1.0e8) {
    return std::format("{:.1f} MDOF/s", dof_per_second / 1.0e6);
  }
  if (dof_per_second >= 1.0e6) {
    return std::format("{:.2f} MDOF/s", dof_per_second / 1.0e6);
  }
  if (dof_per_second >= 1.0e3) {
    return std::format("{:.1f} kDOF/s", dof_per_second / 1.0e3);
  }
  return std::format("{:.0f} DOF/s", dof_per_second);
}

[[nodiscard]] inline std::string formatDecade(const int exponent) {
  return (exponent >= 0) ? std::format("1e+{}", exponent) : std::format("1e{}", exponent);
}

[[nodiscard]] inline std::optional<double> computeDecadeDrop(const double peak, const double current) {
  if (!std::isfinite(peak) || !std::isfinite(current) || peak <= 0.0 || current <= 0.0) {
    return std::nullopt;
  }
  return std::max(0.0, std::log10(peak / current));
}

[[nodiscard]] inline std::string formatDecadeDrop(const double drop) {
  if (drop < 0.05) {
    return " 0.0 dec";
  }
  return std::format("-{:.1f} dec", drop);
}

}  // namespace TuiFormat

template <typename T, int Capacity>
struct RingBuffer {
  std::array<T, static_cast<std::size_t>(Capacity)> data_{};
  int head_{0};
  int count_{0};

  void clear() {
    this->head_ = 0;
    this->count_ = 0;
  }

  void push(const T& value) {
    const int write_index = (this->head_ + this->count_) % Capacity;
    if (this->count_ == Capacity) {
      this->head_ = (this->head_ + 1) % Capacity;
    } else {
      this->count_++;
    }
    this->data_[static_cast<std::size_t>(write_index)] = value;
  }

  [[nodiscard]] int size() const { return this->count_; }

  [[nodiscard]] bool empty() const { return this->count_ == 0; }

  [[nodiscard]] const T& operator[](const int index) const {
    return this->data_[static_cast<std::size_t>((this->head_ + index) % Capacity)];
  }

  [[nodiscard]] const T& front() const { return (*this)[0]; }

  [[nodiscard]] const T& back() const { return (*this)[this->count_ - 1]; }
};

template <int VariableNumber>
struct ResidualBucket {
  int step_begin_{0};
  int step_end_{0};
  Eigen::Vector<Real, VariableNumber> min_{Eigen::Vector<Real, VariableNumber>::Constant(kRealMax)};
  Eigen::Vector<Real, VariableNumber> max_{Eigen::Vector<Real, VariableNumber>::Zero()};
  Eigen::Vector<Real, VariableNumber> last_{Eigen::Vector<Real, VariableNumber>::Zero()};
};

template <int VariableNumber>
struct ResidualHistory {
  using Clock = std::chrono::steady_clock;

  static constexpr int kCapacity = 2048;
  static constexpr int kRecentCapacity = 20;
  static constexpr int kRateHistoryCapacity = 160;
  static constexpr double kTrendThreshold = 0.05;

  enum class TrendEnum : std::uint8_t {
    Decreasing,
    Stagnant,
    Increasing,
  };

  struct RecentSample {
    int step_{0};
    Clock::time_point timestamp_;
    Eigen::Vector<Real, VariableNumber> residual_{Eigen::Vector<Real, VariableNumber>::Zero()};
  };

  std::vector<ResidualBucket<VariableNumber>> buckets_;
  int samples_per_bucket_{1};
  int pending_count_{0};

  RingBuffer<RecentSample, kRecentCapacity> recent_;
  RingBuffer<double, kRateHistoryCapacity> rate_history_;
  Eigen::Vector<Real, VariableNumber> historical_max_{Eigen::Vector<Real, VariableNumber>::Zero()};

  Real global_min_residual_{kRealMax};
  int global_min_var_{-1};
  int global_min_step_{-1};
  Real global_max_residual_{0.0_r};
  int global_max_var_{-1};
  int global_max_step_{-1};
  double geo_mean_max_{0.0};
  std::int64_t total_samples_{0};
  double rate_max_{0.0};
  double rate_min_{kRealMax};

  ResidualHistory() { this->buckets_.reserve(static_cast<std::size_t>(kCapacity)); }

  void clear() {
    this->buckets_.clear();
    this->samples_per_bucket_ = 1;
    this->pending_count_ = 0;
    this->recent_.clear();
    this->rate_history_.clear();
    this->historical_max_.setZero();
    this->global_min_residual_ = kRealMax;
    this->global_min_var_ = -1;
    this->global_min_step_ = -1;
    this->global_max_residual_ = 0.0_r;
    this->global_max_var_ = -1;
    this->global_max_step_ = -1;
    this->geo_mean_max_ = 0.0;
    this->total_samples_ = 0;
    this->rate_max_ = 0.0;
    this->rate_min_ = kRealMax;
  }

  void compactBuckets() {
    const std::size_t merged_count = this->buckets_.size() / 2UZ;
    const std::span<ResidualBucket<VariableNumber>> bucket_span{this->buckets_.data(), 2UZ * merged_count};
    for (const auto [i, pair] : std::views::enumerate(bucket_span | std::views::chunk(2))) {
      const ResidualBucket<VariableNumber>& lhs = pair[0];
      const ResidualBucket<VariableNumber>& rhs = pair[1];
      ResidualBucket<VariableNumber> merged = lhs;
      merged.step_end_ = rhs.step_end_;
      merged.last_ = rhs.last_;
      for (int v = 0; v < VariableNumber; v++) {
        if (rhs.max_(v) > 0.0_r) {
          merged.min_(v) = std::min(merged.min_(v), rhs.min_(v));
          merged.max_(v) = std::max(merged.max_(v), rhs.max_(v));
        }
      }
      this->buckets_[static_cast<std::size_t>(i)] = merged;
    }
    this->buckets_.resize(merged_count);
    this->samples_per_bucket_ *= 2;
  }

  void push(const int step, const Eigen::Vector<Real, VariableNumber>& residual, const Clock::time_point timestamp) {
    this->total_samples_++;
    double log_sum = 0.0;
    int log_count = 0;
    for (int v = 0; v < VariableNumber; v++) {
      if (residual(v) > 0.0_r && std::isfinite(residual(v))) {
        this->historical_max_(v) = std::max(this->historical_max_(v), residual(v));
        log_sum += std::log10(static_cast<double>(residual(v)));
        log_count++;
        if (residual(v) < this->global_min_residual_) {
          this->global_min_residual_ = residual(v);
          this->global_min_var_ = v;
          this->global_min_step_ = step;
        }
        if (residual(v) > this->global_max_residual_) {
          this->global_max_residual_ = residual(v);
          this->global_max_var_ = v;
          this->global_max_step_ = step;
        }
      }
    }
    if (log_count > 0) {
      const double geo_mean = std::pow(10.0, log_sum / static_cast<double>(log_count));
      if (std::isfinite(geo_mean)) {
        this->geo_mean_max_ = std::max(this->geo_mean_max_, geo_mean);
      }
    }

    this->recent_.push(RecentSample{step, timestamp, residual});

    if (this->recent_.size() >= 2) {
      const int lookback = std::min(this->recent_.size() - 1, 4);
      const RecentSample& older = this->recent_[this->recent_.size() - 1 - lookback];
      const double elapsed_s = std::chrono::duration<double>(timestamp - older.timestamp_).count();
      const int delta_step = step - older.step_;
      if (elapsed_s > 1.0e-9 && delta_step > 0) {
        const double local_rate = static_cast<double>(delta_step) / elapsed_s;
        if (std::isfinite(local_rate) && local_rate > 0.0) {
          this->rate_history_.push(local_rate);
          this->rate_max_ = std::max(this->rate_max_, local_rate);
          this->rate_min_ = std::min(this->rate_min_, local_rate);
        }
      }
    }

    if (this->buckets_.empty() || this->pending_count_ == this->samples_per_bucket_) {
      if (static_cast<int>(this->buckets_.size()) == kCapacity) {
        this->compactBuckets();
      }
      ResidualBucket<VariableNumber> fresh{};
      fresh.step_begin_ = step;
      this->buckets_.push_back(fresh);
      this->pending_count_ = 0;
    }

    ResidualBucket<VariableNumber>& bucket = this->buckets_.back();
    bucket.step_end_ = step;
    bucket.last_ = residual;
    for (int v = 0; v < VariableNumber; v++) {
      if (residual(v) > 0.0_r && std::isfinite(residual(v))) {
        bucket.min_(v) = std::min(bucket.min_(v), residual(v));
        bucket.max_(v) = std::max(bucket.max_(v), residual(v));
      }
    }
    this->pending_count_++;
  }

  [[nodiscard]] double computeAverageThroughput(const int current_step, const int iteration_start,
                                                const double phase_elapsed_s) const {
    const int completed_steps = current_step - iteration_start;
    if (phase_elapsed_s > 1.0e-9 && completed_steps > 0) {
      return static_cast<double>(completed_steps) / phase_elapsed_s;
    }
    return 0.0;
  }

  [[nodiscard]] double computeThroughput(const int current_step, const int iteration_start,
                                         const double phase_elapsed_s) const {
    if (this->recent_.size() >= 2) {
      const RecentSample& first = this->recent_.front();
      const RecentSample& last = this->recent_.back();
      const double elapsed_s = std::chrono::duration<double>(last.timestamp_ - first.timestamp_).count();
      const int delta_step = last.step_ - first.step_;
      if (elapsed_s > 1.0e-9 && delta_step > 0) {
        return static_cast<double>(delta_step) / elapsed_s;
      }
    }
    return this->computeAverageThroughput(current_step, iteration_start, phase_elapsed_s);
  }

  [[nodiscard]] std::optional<double> computeLogSlopePer1000(const int variable_index) const {
    std::inplace_vector<std::pair<double, double>, static_cast<std::size_t>(kRecentCapacity)> points;
    double sum_x = 0.0;
    double sum_y = 0.0;
    for (int i = 0; i < this->recent_.size(); i++) {
      const RecentSample& sample = this->recent_[i];
      const Real value = sample.residual_(variable_index);
      if (value > 0.0_r && std::isfinite(value)) {
        const double x = static_cast<double>(sample.step_);
        const double y = std::log10(static_cast<double>(value));
        points.emplace_back(x, y);
        sum_x += x;
        sum_y += y;
      }
    }
    if (points.size() < 2UZ) {
      return std::nullopt;
    }
    const double mean_x = sum_x / static_cast<double>(points.size());
    const double mean_y = sum_y / static_cast<double>(points.size());
    double s_xx = 0.0;
    double s_xy = 0.0;
    for (const auto [x, y] : points) {
      const double dx = x - mean_x;
      const double dy = y - mean_y;
      s_xx += dx * dx;
      s_xy += dx * dy;
    }
    if (s_xx <= 0.0) {
      return std::nullopt;
    }
    return (s_xy / s_xx) * 1000.0;
  }

  [[nodiscard]] static TrendEnum classifyTrend(const std::optional<double> slope) {
    return slope
        .transform([](const double value) -> TrendEnum {
          if (value < -kTrendThreshold) {
            return TrendEnum::Decreasing;
          }
          if (value > kTrendThreshold) {
            return TrendEnum::Increasing;
          }
          return TrendEnum::Stagnant;
        })
        .value_or(TrendEnum::Stagnant);
  }
};

template <typename SimulationControl>
struct CommandLineTui {
  using Clock = std::chrono::steady_clock;
  using TrendEnum = ResidualHistory<SimulationControl::kConservedVariableNumber>::TrendEnum;

  static constexpr int kVariableNumber = SimulationControl::kConservedVariableNumber;
  static constexpr std::chrono::milliseconds kTuiRefreshInterval{100};
  static constexpr int kHeaderHeight = 3;
  static constexpr int kProgressHeight = 3;
  static constexpr int kSidePanelMinWidth = 84;
  static constexpr int kLeftAxisWidth = 8;
  static constexpr int kMaxDecades = 16;

  enum class PhaseEnum : std::uint8_t {
    Mesh,
    Solver,
    SolverFinished,
    View,
    ViewFinished,
  };

  struct PhaseBadgeStyle {
    std::string_view glyph_;
    std::string_view label_;
    RgbColor fg_;
    RgbColor bg_;
    RgbColor border_;
  };

  struct LayoutMetrics {
    int width_{120};
    int height_{40};
    int middle_h_{34};
    bool compact_mode_{false};
    bool show_side_panel_{false};
    bool show_throughput_{false};
    bool show_inline_legend_{false};
    bool tall_vars_{false};
    int left_outer_w_{120};
    int side_outer_w_{0};
    int residual_h_{26};
    int throughput_h_{8};
    int r1_h_{0};
    int r2_h_{0};
    int r3_h_{0};
  };

  // Precomputed once per frame so card row renderers stay purely declarative.
  struct FrameMetrics {
    PhaseBadgeStyle badge_;
    double solver_wall_s_{0.0};
    double view_wall_s_{0.0};
    double active_wall_s_{0.0};
    double cur_rate_{0.0};
    double avg_rate_{0.0};
    double view_rate_{0.0};
    double progress_fraction_{0.0};
    std::string eta_text_{"--:--:--"};
    int min_var_{-1};
    int max_var_{-1};
    std::optional<double> geo_mean_;
    std::optional<double> mean_slope_per_1k_;
    std::array<TrendEnum, static_cast<std::size_t>(kVariableNumber)> trends_{};
    int dec_count_{0};
    int stag_count_{0};
    int inc_count_{0};
    int x_min_{0};
    int x_max_{10};
    int plot_w_{0};
    int plot_h_{0};
    bool can_plot_{false};
  };

  struct VerticalScale {
    int stride_{1};
    int tick_intervals_{1};
    int rows_per_tick_{1};
    double anchor_dot_y_{0.0};
    double dots_per_decade_{4.0};
  };

  ResidualHistory<kVariableNumber> history_;
  Real delta_time_{0.0_r};
  Real time_start_{0.0_r};
  Real cfl_{0.0_r};
  Clock::time_point phase_start_{Clock::now()};
  Clock::time_point last_render_;
  double mesh_elapsed_s_{0.0};
  double solver_elapsed_s_{0.0};
  double view_elapsed_s_{0.0};

  // Pre-allocated scratch buffers reused across frames to avoid steady-state heap allocations.
  std::vector<Real> col_min_;
  std::vector<Real> col_max_;
  std::vector<Real> col_last_;
  std::vector<std::uint8_t> col_has_data_;
  std::vector<std::uint8_t> col_has_bucket_;
  std::vector<int> y_tick_row_exponent_;
  std::vector<std::uint8_t> y_tick_row_has_label_;
  std::vector<std::uint8_t> x_axis_has_tick_;
  std::string device_name_;
  std::string case_name_;
  std::string frame_buffer_;
  std::string x_label_line_;
  std::string short_solver_output_dir_{"-"};
  std::string short_view_output_dir_{"-"};
  BrailleCanvas canvas_;
  BrailleCanvas speed_canvas_;

  Isize node_number_{0};
  Isize volume_element_number_{0};
  Isize dof_number_{0};
  int iteration_start_{0};
  int iteration_end_{0};
  int current_step_{0};
  int error_output_interval_{1};
  int snapshot_total_{0};
  int snapshot_completed_{0};
  int y_lo_{-4};
  int y_hi_{0};
  double speed_y_min_{0.0};
  double speed_y_max_{10.0};

  TerminalScreen screen_;
  ColorModeEnum color_mode_{TerminalScreen::detectColorMode()};
  bool has_rendered_{false};
  bool mesh_ready_{false};
  bool solver_started_{false};
  bool solver_completed_{false};
  bool solver_failed_{false};
  bool view_started_{false};
  bool view_completed_{false};
  bool summary_printed_{false};
  PhaseEnum phase_{PhaseEnum::Mesh};
  bool y_range_initialized_{false};

  CommandLineTui() : device_name_(TuiFormat::buildDeviceName()) { this->frame_buffer_.reserve(65536UZ); }

  CommandLineTui(const CommandLineTui&) = delete ("CommandLineTui manages terminal screen state and cannot be copied.");
  CommandLineTui& operator=(const CommandLineTui&) =
      delete ("CommandLineTui manages terminal screen state and cannot be copied.");
  CommandLineTui(CommandLineTui&&) = delete ("CommandLineTui manages terminal screen state and cannot be moved.");
  CommandLineTui& operator=(CommandLineTui&&) =
      delete ("CommandLineTui manages terminal screen state and cannot be moved.");

  [[nodiscard]] static int niceCeil(const int value) {
    const std::int64_t target = std::max<std::int64_t>(value, 1);
    std::int64_t base = 1;
    while (base * 10 < target) {
      base *= 10;
    }
    if (target <= base) {
      return static_cast<int>(base);
    }
    if (target <= 2 * base) {
      return static_cast<int>(2 * base);
    }
    if (target <= 5 * base) {
      return static_cast<int>(5 * base);
    }
    return std::saturating_cast<int>(10 * base);
  }

  static constexpr std::array<RgbColor, static_cast<std::size_t>(kVariableNumber)> getRgbPalette() {
    std::array<RgbColor, static_cast<std::size_t>(kVariableNumber)> palette{};
    for (int i = 0; i < kVariableNumber; i++) {
      palette[static_cast<std::size_t>(i)] = getConservedVariableRgb<SimulationControl>(i);
    }
    return palette;
  }

  [[nodiscard]] PhaseBadgeStyle getPhaseBadgeStyle() const {
    if (this->solver_failed_) {
      return PhaseBadgeStyle{
          .glyph_ = "✗",
          .label_ = "FAIL",
          .fg_ = TerminalPalette::kBadgeFailFg,
          .bg_ = TerminalPalette::kBadgeFailBg,
          .border_ = TerminalPalette::kBoxFail,
      };
    }
    switch (this->phase_) {
    case PhaseEnum::Mesh:
      return PhaseBadgeStyle{
          .glyph_ = "●",
          .label_ = "MESH",
          .fg_ = TerminalPalette::kBadgeMeshFg,
          .bg_ = TerminalPalette::kBadgeMeshBg,
          .border_ = TerminalPalette::kBoxHeader,
      };
    case PhaseEnum::Solver:
      return PhaseBadgeStyle{
          .glyph_ = "●",
          .label_ = "SOLVE",
          .fg_ = TerminalPalette::kBadgeSolveFg,
          .bg_ = TerminalPalette::kBadgeSolveBg,
          .border_ = TerminalPalette::kBoxResidual,
      };
    case PhaseEnum::SolverFinished:
      return PhaseBadgeStyle{
          .glyph_ = "✓",
          .label_ = "SOLVED",
          .fg_ = TerminalPalette::kBadgeDoneFg,
          .bg_ = TerminalPalette::kBadgeDoneBg,
          .border_ = TerminalPalette::kBoxStats,
      };
    case PhaseEnum::View:
      return PhaseBadgeStyle{
          .glyph_ = "●",
          .label_ = "VIEW",
          .fg_ = TerminalPalette::kBadgeViewFg,
          .bg_ = TerminalPalette::kBadgeViewBg,
          .border_ = TerminalPalette::kBoxWarn,
      };
    case PhaseEnum::ViewFinished:
      return PhaseBadgeStyle{
          .glyph_ = "✓",
          .label_ = "DONE",
          .fg_ = TerminalPalette::kBadgeDoneFg,
          .bg_ = TerminalPalette::kBadgeDoneBg,
          .border_ = TerminalPalette::kBoxStats,
      };
    default:
      std::unreachable();
    }
  }

  [[nodiscard]] std::string_view activeShortOutputDirectory() const {
    return (this->phase_ == PhaseEnum::View || this->phase_ == PhaseEnum::ViewFinished)
               ? this->short_view_output_dir_
               : this->short_solver_output_dir_;
  }

  void enterAlternateScreen() { this->screen_.enter(); }

  void leaveAlternateScreen() { this->screen_.leave(); }

  [[nodiscard]] bool isRenderDue(const Clock::time_point now) const {
    return !this->has_rendered_ || (now - this->last_render_ >= kTuiRefreshInterval);
  }

  void setMeshFile(const std::filesystem::path& mesh_file_path) { this->case_name_ = mesh_file_path.stem().string(); }

  void setMeshReady(const Isize node_number, const Isize volume_element_number, const Isize dof_number,
                    const double elapsed_s) {
    this->node_number_ = node_number;
    this->volume_element_number_ = volume_element_number;
    this->dof_number_ = dof_number;
    this->mesh_elapsed_s_ = elapsed_s;
    this->mesh_ready_ = true;
    this->phase_ = PhaseEnum::Mesh;
  }

  void initializeSolver(const int iteration_start, const int iteration_end, const Real delta_time,
                        const Real time_start, const int error_output_interval,
                        const std::filesystem::path& output_directory, const Clock::time_point phase_start,
                        const Real cfl = 0.0_r) {
    this->iteration_start_ = iteration_start;
    this->iteration_end_ = iteration_end;
    this->current_step_ = iteration_start;
    this->delta_time_ = delta_time;
    this->time_start_ = time_start;
    this->cfl_ = cfl;
    this->error_output_interval_ = std::max(error_output_interval, 1);
    this->short_solver_output_dir_ = TuiFormat::shortenPath(output_directory);
    if (const std::string dir_name = TuiFormat::extractDirectoryName(output_directory); !dir_name.empty()) {
      this->case_name_ = dir_name;
    }
    this->phase_start_ = phase_start;
    this->solver_started_ = true;
    this->solver_completed_ = false;
    this->solver_failed_ = false;
    this->phase_ = PhaseEnum::Solver;
    this->history_.clear();
    this->y_range_initialized_ = false;
    this->y_lo_ = -4;
    this->y_hi_ = 0;
  }

  void recordSample(const int step, const Eigen::Vector<Real, kVariableNumber>& residual,
                    const Clock::time_point timestamp) {
    this->current_step_ = step;
    this->history_.push(step, residual, timestamp);
  }

  void finalizeSolver(const int step, const bool completed, const double elapsed_s) {
    this->current_step_ = step;
    this->solver_elapsed_s_ = elapsed_s;
    this->solver_completed_ = completed;
    this->solver_failed_ = !completed;
    this->phase_ = PhaseEnum::SolverFinished;
  }

  void initializeView(const int snapshot_total, const std::filesystem::path& output_directory,
                      const Clock::time_point phase_start) {
    this->snapshot_total_ = snapshot_total;
    this->snapshot_completed_ = 0;
    this->short_view_output_dir_ = TuiFormat::shortenPath(output_directory);
    this->phase_start_ = phase_start;
    this->view_started_ = true;
    this->view_completed_ = false;
    this->phase_ = PhaseEnum::View;
  }

  void updateView(const int snapshot_completed) { this->snapshot_completed_ = snapshot_completed; }

  void finalizeView(const double elapsed_s) {
    this->view_elapsed_s_ = elapsed_s;
    this->view_completed_ = true;
    this->phase_ = PhaseEnum::ViewFinished;
  }

  void updateVerticalRange() {
    const Real data_min = this->history_.global_min_residual_;
    const Real data_max = this->history_.global_max_residual_;
    if (data_max <= 0.0_r || !std::isfinite(data_min) || !std::isfinite(data_max)) {
      this->y_range_initialized_ = false;
      this->y_lo_ = -4;
      this->y_hi_ = 0;
      return;
    }

    int target_hi = static_cast<int>(std::ceil(std::log10(static_cast<double>(data_max))));
    int target_lo = static_cast<int>(std::floor(std::log10(static_cast<double>(data_min))));
    if (target_hi - target_lo < 2) {
      target_lo = target_hi - 2;
    }
    if (target_hi - target_lo > kMaxDecades) {
      target_lo = target_hi - kMaxDecades;
    }

    if (!this->y_range_initialized_) {
      this->y_lo_ = target_lo;
      this->y_hi_ = target_hi;
      this->y_range_initialized_ = true;
      return;
    }

    // Hysteresis: expand immediately on exceedance, shrink only after > 1 decade of contraction.
    if (target_hi > this->y_hi_ || target_hi < this->y_hi_ - 1) {
      this->y_hi_ = target_hi;
    }
    if (target_lo < this->y_lo_ || target_lo > this->y_lo_ + 1) {
      this->y_lo_ = target_lo;
    }
    if (this->y_hi_ - this->y_lo_ < 2) {
      this->y_lo_ = this->y_hi_ - 2;
    }
    if (this->y_hi_ - this->y_lo_ > kMaxDecades) {
      this->y_lo_ = this->y_hi_ - kMaxDecades;
    }
  }

  [[nodiscard]] VerticalScale computeVerticalScale(const int plot_h) const {
    const int decades = std::max(1, this->y_hi_ - this->y_lo_);
    const int available_rows = std::max(1, plot_h - 1);
    const int max_intervals = std::max(1, available_rows / 2);

    int stride = 1;
    int tick_intervals = decades;
    constexpr std::array<int, 8> kStrides{1, 2, 3, 4, 5, 8, 10, 16};
    for (const int candidate : kStrides) {
      stride = candidate;
      tick_intervals = (decades + candidate - 1) / candidate;
      if (tick_intervals <= max_intervals) {
        break;
      }
    }
    const int rows_per_tick = std::max(1, available_rows / tick_intervals);
    const double anchor_dot_y = static_cast<double>(4 * (plot_h - 1)) + 1.5;
    const double dots_per_decade = static_cast<double>(4 * rows_per_tick) / static_cast<double>(stride);
    return VerticalScale{
        .stride_ = stride,
        .tick_intervals_ = tick_intervals,
        .rows_per_tick_ = rows_per_tick,
        .anchor_dot_y_ = anchor_dot_y,
        .dots_per_decade_ = dots_per_decade,
    };
  }

  [[nodiscard]] int mapLogToDotY(const double log10_value, const int dot_height, const VerticalScale& y_scale) const {
    const double dot_y =
        y_scale.anchor_dot_y_ - (log10_value - static_cast<double>(this->y_lo_)) * y_scale.dots_per_decade_;
    return std::clamp(static_cast<int>(std::lround(dot_y)), 0, dot_height - 1);
  }

  void computeHorizontalRange(int& x_min, int& x_max) const {
    x_min = this->iteration_start_;
    const int min_span = std::max(10, this->error_output_interval_);
    const int nice_span = CommandLineTui::niceCeil(std::max(this->current_step_ - x_min, min_span));
    if (this->iteration_end_ > x_min) {
      const std::int64_t expanded_end = static_cast<std::int64_t>(x_min) + static_cast<std::int64_t>(nice_span);
      x_max = static_cast<int>(std::min<std::int64_t>(this->iteration_end_, expanded_end));
    } else {
      x_max = x_min + nice_span;
    }
  }

  [[nodiscard]] static int mapStepToDotX(const int step, const int x_min, const double x_span, const int dot_w) {
    const double pos = (static_cast<double>(step - x_min) / x_span) * static_cast<double>(dot_w);
    return std::clamp(static_cast<int>(std::floor(pos)), 0, dot_w - 1);
  }

  void rasterizeCurves(const int plot_w, const int plot_h, const int x_min, const int x_max,
                       const VerticalScale& y_scale) {
    this->canvas_.resizeAndClear(plot_w, plot_h);
    if (this->history_.buckets_.empty()) {
      return;
    }

    const int dot_w = this->canvas_.dotWidth();
    const int dot_h = this->canvas_.dotHeight();
    const std::size_t dot_w_size = static_cast<std::size_t>(dot_w);
    if (this->col_min_.size() != dot_w_size) {
      this->col_min_.resize(dot_w_size);
      this->col_max_.resize(dot_w_size);
      this->col_last_.resize(dot_w_size);
      this->col_has_data_.resize(dot_w_size);
      this->col_has_bucket_.resize(dot_w_size);
    }

    const double x_span = static_cast<double>(x_max - x_min);

    for (int v = 0; v < kVariableNumber; v++) {
      std::ranges::fill(this->col_min_, kRealMax);
      std::ranges::fill(this->col_max_, 0.0_r);
      std::ranges::fill(this->col_last_, 0.0_r);
      std::ranges::fill(this->col_has_data_, std::uint8_t{0});
      std::ranges::fill(this->col_has_bucket_, std::uint8_t{0});

      int max_reached_col = -1;
      for (const ResidualBucket<kVariableNumber>& bucket : this->history_.buckets_) {
        if (bucket.step_end_ < x_min || bucket.step_begin_ > x_max) {
          continue;
        }
        const int col_begin = CommandLineTui::mapStepToDotX(bucket.step_begin_, x_min, x_span, dot_w);
        const int col_end = CommandLineTui::mapStepToDotX(bucket.step_end_, x_min, x_span, dot_w);
        max_reached_col = std::max(max_reached_col, col_end);
        const bool bucket_has_positive = bucket.max_(v) > 0.0_r;
        const bool last_valid = bucket.last_(v) > 0.0_r && std::isfinite(bucket.last_(v));
        for (int c = col_begin; c <= col_end; c++) {
          const std::size_t idx = static_cast<std::size_t>(c);
          this->col_has_bucket_[idx] = 1U;
          this->col_last_[idx] = last_valid ? bucket.last_(v) : 0.0_r;
          if (bucket_has_positive) {
            this->col_min_[idx] = std::min(this->col_min_[idx], bucket.min_(v));
            this->col_max_[idx] = std::max(this->col_max_[idx], bucket.max_(v));
            this->col_has_data_[idx] = 1U;
          }
        }
      }

      if (max_reached_col < 0) {
        continue;
      }

      const std::int8_t color_index = static_cast<std::int8_t>(v);
      bool have_prev = false;
      int prev_y_top = 0;
      int prev_y_bot = 0;
      Real last_valid_value = 0.0_r;

      for (int c = 0; c <= max_reached_col; c++) {
        const std::size_t idx = static_cast<std::size_t>(c);
        if (this->col_has_data_[idx] != 0U) {
          const int y_top = this->mapLogToDotY(std::log10(static_cast<double>(this->col_max_[idx])), dot_h, y_scale);
          const int y_bot = this->mapLogToDotY(std::log10(static_cast<double>(this->col_min_[idx])), dot_h, y_scale);
          int draw_top = y_top;
          int draw_bot = y_bot;
          if (have_prev) {
            if (prev_y_bot + 1 < y_top) {
              draw_top = prev_y_bot + 1;
            } else if (prev_y_top - 1 > y_bot) {
              draw_bot = prev_y_top - 1;
            }
          }
          this->canvas_.drawVerticalSegment(c, draw_top, draw_bot, color_index);
          prev_y_top = y_top;
          prev_y_bot = y_bot;
          have_prev = true;
          last_valid_value = this->col_last_[idx];
        } else if (this->col_has_bucket_[idx] != 0U) {
          have_prev = false;
          last_valid_value = 0.0_r;
        } else if (last_valid_value > 0.0_r) {
          const int y = this->mapLogToDotY(std::log10(static_cast<double>(last_valid_value)), dot_h, y_scale);
          this->canvas_.setDot(c, y, color_index);
          prev_y_top = y;
          prev_y_bot = y;
          have_prev = true;
        }
      }
    }
  }

  void rasterizeThroughput(const int plot_w, const int plot_h) {
    this->speed_canvas_.resizeAndClear(plot_w, plot_h);
    const int n = this->history_.rate_history_.size();
    if (n == 0 || plot_w < 2 || plot_h < 1) {
      this->speed_y_min_ = 0.0;
      this->speed_y_max_ = 10.0;
      return;
    }

    double visible_min = kRealMax;
    double visible_max = 0.0;
    for (int i = 0; i < n; i++) {
      const double rate = this->history_.rate_history_[i];
      visible_min = std::min(visible_min, rate);
      visible_max = std::max(visible_max, rate);
    }

    // Tight auto-ranging highlights real throughput variations with a clean line trace.
    const double spread = visible_max - visible_min;
    if (spread < visible_max * 0.06) {
      const double center = 0.5 * (visible_min + visible_max);
      const double half_band = std::max(center * 0.15, 0.5);
      this->speed_y_min_ = std::max(0.0, center - half_band);
      this->speed_y_max_ = center + half_band;
    } else {
      const double pad = std::max(spread * 0.15, visible_max * 0.04);
      this->speed_y_min_ = std::max(0.0, visible_min - pad);
      this->speed_y_max_ = visible_max + pad;
    }

    const double span = std::max(this->speed_y_max_ - this->speed_y_min_, 1.0e-6);
    const int dot_w = this->speed_canvas_.dotWidth();
    const int dot_h = this->speed_canvas_.dotHeight();
    int prev_y = -1;
    for (int c = 0; c < dot_w; c++) {
      double sample_rate = this->history_.rate_history_[0];
      if (n > 1) {
        const double pos = static_cast<double>(c) * static_cast<double>(n - 1) / static_cast<double>(dot_w - 1);
        const int i0 = static_cast<int>(std::floor(pos));
        const int i1 = std::min(i0 + 1, n - 1);
        const double frac = pos - static_cast<double>(i0);
        sample_rate = this->history_.rate_history_[i0] * (1.0 - frac) + this->history_.rate_history_[i1] * frac;
      }
      const double norm = std::clamp((sample_rate - this->speed_y_min_) / span, 0.0, 1.0);
      const int y =
          std::clamp(static_cast<int>(std::lround((1.0 - norm) * static_cast<double>(dot_h - 1))), 0, dot_h - 1);
      if (prev_y >= 0) {
        this->speed_canvas_.drawVerticalSegment(c, prev_y, y, 0);
      } else {
        this->speed_canvas_.setDot(c, y, 0);
      }
      prev_y = y;
    }
  }

  void prepareVerticalTicks(const int plot_h, const VerticalScale& y_scale) {
    const std::size_t row_count = static_cast<std::size_t>(plot_h);
    this->y_tick_row_exponent_.assign(row_count, 0);
    this->y_tick_row_has_label_.assign(row_count, std::uint8_t{0});

    for (int i = 0; i <= y_scale.tick_intervals_; i++) {
      const int row = (plot_h - 1) - i * y_scale.rows_per_tick_;
      if (row < 0) {
        break;
      }
      const std::size_t idx = static_cast<std::size_t>(row);
      this->y_tick_row_exponent_[idx] = this->y_lo_ + i * y_scale.stride_;
      this->y_tick_row_has_label_[idx] = 1U;
    }
  }

  void prepareHorizontalTicks(const int left_inner_w, const int plot_w, const int x_min, const int x_max) {
    this->x_axis_has_tick_.assign(static_cast<std::size_t>(plot_w), std::uint8_t{0});
    this->x_label_line_.assign(static_cast<std::size_t>(left_inner_w), ' ');

    const int span = x_max - x_min;
    if (span <= 0 || plot_w < 2) {
      return;
    }
    const int target_intervals = std::clamp(plot_w / 12, 1, 6);
    const int raw_step =
        std::max(1, static_cast<int>(std::ceil(static_cast<double>(span) / static_cast<double>(target_intervals))));
    const int tick_step = CommandLineTui::niceCeil(raw_step);

    int last_label_end = -1;
    for (std::int64_t val = x_min; val <= x_max; val += tick_step) {
      const double frac = static_cast<double>(val - x_min) / static_cast<double>(span);
      const int col = static_cast<int>(std::lround(frac * static_cast<double>(plot_w - 1)));
      const std::string label = TuiFormat::formatAxisStep(val);
      const int label_len = static_cast<int>(label.size());
      int start = std::max(kLeftAxisWidth + col - label_len / 2, kLeftAxisWidth - 1);
      if (start + label_len > left_inner_w - 1) {
        start = left_inner_w - 1 - label_len;
      }
      if (start < 0 || (last_label_end >= 0 && start < last_label_end + 2)) {
        continue;
      }
      this->x_axis_has_tick_[static_cast<std::size_t>(col)] = 1U;
      const std::size_t start_col = static_cast<std::size_t>(start);
      for (std::size_t i = 0; i < label.size(); i++) {
        this->x_label_line_[start_col + i] = label[i];
      }
      last_label_end = start + label_len;
    }
  }

  [[nodiscard]] LayoutMetrics computeLayout(const int width, const int height) const {
    LayoutMetrics m{};
    m.width_ = width;
    m.height_ = height;

    if (height < 10) {
      m.compact_mode_ = true;
      return m;
    }

    m.middle_h_ = height - kHeaderHeight - kProgressHeight;
    m.show_side_panel_ = (width >= kSidePanelMinWidth);

    if (m.show_side_panel_) {
      // Narrower right column (34 cols at 120w) gives the main plot column 86 cols (86 + 34 = 120).
      if (width >= 116) {
        m.side_outer_w_ = std::clamp((width * 28) / 100, 34, 38);
      } else if (width >= 100) {
        m.side_outer_w_ = 32;
      } else {
        m.side_outer_w_ = 30;
      }
      m.left_outer_w_ = width - m.side_outer_w_;
    } else {
      m.left_outer_w_ = width;
    }

    m.show_throughput_ = (m.middle_h_ >= 24 && m.left_outer_w_ >= 44);
    m.throughput_h_ = m.show_throughput_ ? std::clamp(m.middle_h_ / 4, 7, 8) : 0;
    m.residual_h_ = m.middle_h_ - m.throughput_h_;
    m.show_inline_legend_ = (!m.show_side_panel_ && m.residual_h_ >= 8 && m.left_outer_w_ >= 34);

    if (m.show_side_panel_) {
      const int tall_r1_need = 2 * kVariableNumber + 2;
      const int compact_r1_need = kVariableNumber + 2;
      if (m.middle_h_ >= tall_r1_need + 18 && m.side_outer_w_ >= 32) {
        m.tall_vars_ = true;
        m.r1_h_ = tall_r1_need;
        m.r2_h_ = 10;
        m.r3_h_ = m.middle_h_ - m.r1_h_ - m.r2_h_;
      } else if (m.middle_h_ >= compact_r1_need + 14) {
        m.r1_h_ = compact_r1_need;
        m.r2_h_ = std::min(10, (m.middle_h_ - m.r1_h_) / 2);
        m.r3_h_ = m.middle_h_ - m.r1_h_ - m.r2_h_;
      } else if (m.middle_h_ >= compact_r1_need + 7) {
        m.r1_h_ = compact_r1_need;
        m.r2_h_ = m.middle_h_ - m.r1_h_;
      } else {
        m.r1_h_ = m.middle_h_;
      }
    }
    return m;
  }

  [[nodiscard]] FrameMetrics computeFrameMetrics(const LayoutMetrics& layout,
                                                 const Eigen::Vector<Real, kVariableNumber>& latest_residual,
                                                 const int residual_step, const Clock::time_point now) const {
    FrameMetrics f{};
    f.badge_ = this->getPhaseBadgeStyle();

    const double phase_wall_s = std::chrono::duration<double>(now - this->phase_start_).count();
    f.solver_wall_s_ = (this->phase_ == PhaseEnum::Solver) ? phase_wall_s : this->solver_elapsed_s_;
    f.view_wall_s_ = (this->phase_ == PhaseEnum::View) ? phase_wall_s : this->view_elapsed_s_;
    f.cur_rate_ = this->history_.computeThroughput(this->current_step_, this->iteration_start_, f.solver_wall_s_);
    f.avg_rate_ =
        this->history_.computeAverageThroughput(this->current_step_, this->iteration_start_, f.solver_wall_s_);
    f.view_rate_ = (f.view_wall_s_ > 1.0e-9 && this->snapshot_completed_ > 0)
                       ? static_cast<double>(this->snapshot_completed_) / f.view_wall_s_
                       : 0.0;

    if (this->phase_ == PhaseEnum::Mesh) {
      f.active_wall_s_ = this->mesh_elapsed_s_;
      f.progress_fraction_ = this->mesh_ready_ ? 1.0 : 0.0;
    } else if (this->phase_ == PhaseEnum::Solver || this->phase_ == PhaseEnum::SolverFinished) {
      f.active_wall_s_ = f.solver_wall_s_;
      const int total = this->iteration_end_ - this->iteration_start_;
      f.progress_fraction_ = (total > 0)
                                 ? std::clamp(static_cast<double>(this->current_step_ - this->iteration_start_) /
                                                  static_cast<double>(total),
                                              0.0, 1.0)
                                 : 0.0;
      if (this->phase_ == PhaseEnum::SolverFinished) {
        f.eta_text_ = "00:00:00";
      } else if (f.cur_rate_ > 0.0 && this->current_step_ < this->iteration_end_) {
        f.eta_text_ =
            TuiFormat::formatDuration(static_cast<double>(this->iteration_end_ - this->current_step_) / f.cur_rate_);
      }
    } else {
      f.active_wall_s_ = f.view_wall_s_;
      f.progress_fraction_ =
          (this->snapshot_total_ > 0)
              ? std::clamp(static_cast<double>(this->snapshot_completed_) / static_cast<double>(this->snapshot_total_),
                           0.0, 1.0)
              : 1.0;
      if (this->phase_ == PhaseEnum::ViewFinished || this->snapshot_completed_ >= this->snapshot_total_) {
        f.eta_text_ = "00:00:00";
      } else if (f.view_rate_ > 0.0) {
        f.eta_text_ = TuiFormat::formatDuration(static_cast<double>(this->snapshot_total_ - this->snapshot_completed_) /
                                                f.view_rate_);
      }
    }

    if (residual_step >= 0) {
      double log_sum = 0.0;
      int log_count = 0;
      double slope_sum = 0.0;
      int slope_count = 0;
      for (int v = 0; v < kVariableNumber; v++) {
        const Real val = latest_residual(v);
        if (std::isfinite(val)) {
          if (f.min_var_ < 0 || val < latest_residual(f.min_var_)) {
            f.min_var_ = v;
          }
          if (f.max_var_ < 0 || val > latest_residual(f.max_var_)) {
            f.max_var_ = v;
          }
          if (val > 0.0_r) {
            log_sum += std::log10(static_cast<double>(val));
            log_count++;
          }
        }
        const std::optional<double> slope = this->history_.computeLogSlopePer1000(v);
        if (slope.has_value()) {
          slope_sum += *slope;
          slope_count++;
        }
        const TrendEnum trend = ResidualHistory<kVariableNumber>::classifyTrend(slope);
        f.trends_[static_cast<std::size_t>(v)] = trend;
        if (trend == TrendEnum::Decreasing) {
          f.dec_count_++;
        } else if (trend == TrendEnum::Increasing) {
          f.inc_count_++;
        } else {
          f.stag_count_++;
        }
      }
      if (log_count > 0) {
        f.geo_mean_ = std::pow(10.0, log_sum / static_cast<double>(log_count));
      }
      if (slope_count > 0) {
        f.mean_slope_per_1k_ = slope_sum / static_cast<double>(slope_count);
      }
    }

    const int left_inner_w = layout.left_outer_w_ - 2;
    const int residual_inner_h = layout.residual_h_ - 2 - (layout.show_inline_legend_ ? 1 : 0);
    f.plot_w_ = left_inner_w - kLeftAxisWidth - 1;
    f.plot_h_ = residual_inner_h - 2;
    f.can_plot_ = (!layout.compact_mode_) && f.plot_w_ >= 2 && f.plot_h_ >= 2;
    if (f.can_plot_) {
      this->computeHorizontalRange(f.x_min_, f.x_max_);
    }
    return f;
  }

  void appendAxisTick(const std::string_view label) {
    TerminalPalette::appendFg(this->frame_buffer_, TerminalPalette::kMutedFg, this->color_mode_);
    const int label_cols = TerminalLine::utf8DisplayWidth(label);
    if (label_cols <= 5) {
      this->frame_buffer_.append(static_cast<std::size_t>(6 - label_cols), ' ');
      this->frame_buffer_.append(label);
      this->frame_buffer_.push_back(' ');
    } else {
      TerminalLine::appendTruncatedText(this->frame_buffer_, label, 6);
      this->frame_buffer_.push_back(' ');
    }
    TerminalPalette::appendFg(this->frame_buffer_, TerminalPalette::kDividerFg, this->color_mode_);
    this->frame_buffer_.append("┤");
  }

  void appendAxisBlank() {
    this->frame_buffer_.append("       ");
    TerminalPalette::appendFg(this->frame_buffer_, TerminalPalette::kDividerFg, this->color_mode_);
    this->frame_buffer_.append("│");
  }

  static void appendTrendGlyph(TerminalLine& line, const TrendEnum trend) {
    if (trend == TrendEnum::Decreasing) {
      line.appendGlyph("▼", 1, TerminalPalette::kGoodFg, true);
    } else if (trend == TrendEnum::Increasing) {
      line.appendGlyph("▲", 1, TerminalPalette::kBadFg, true);
    } else {
      line.appendGlyph("▶", 1, TerminalPalette::kWarnFg);
    }
  }

  static void appendVariablePrefix(TerminalLine& line, const int var_index, const int extra_gap) {
    const std::string_view var_name = getConservedVariableName<SimulationControl>(var_index);
    const RgbColor var_color = getConservedVariableRgb<SimulationControl>(var_index);
    line.appendSpaces(1);
    line.appendGlyph("■", 1, var_color);
    line.appendSpaces(1);
    line.appendText(var_name, var_color, true, false);
    line.appendSpaces(5 - static_cast<int>(var_name.size()) + extra_gap);
  }

  [[nodiscard]] static RgbColor getDecadeDropColor(const double drop) {
    return (drop >= 1.0) ? TerminalPalette::kGoodFg : TerminalPalette::kMutedFg;
  }

  static void appendDecadeDrop(TerminalLine& line, const Real peak, const Real value) {
    const auto [text, color] =
        TuiFormat::computeDecadeDrop(static_cast<double>(peak), static_cast<double>(value))
            .transform([](const double drop) -> std::pair<std::string, RgbColor> {
              return {TuiFormat::formatDecadeDrop(drop), CommandLineTui::getDecadeDropColor(drop)};
            })
            .value_or(std::pair<std::string, RgbColor>{std::string{"      --"}, TerminalPalette::kMutedFg});
    line.appendText(text, color, false, false);
  }

  static void appendResidualValue(TerminalLine& line, const Real value, const int col_width) {
    const bool finite = std::isfinite(value);
    const std::string text = finite ? std::format("{:.2e}", value) : std::string{formatNonfiniteValue(value)};
    line.appendFixedText(text, col_width, finite ? TerminalPalette::kInkFg : TerminalPalette::kBadFg, true);
  }

  [[nodiscard]] double computeResidualMeterFraction(const Real value) const {
    if (!std::isfinite(value) || value <= 0.0_r) {
      return 0.0;
    }
    const double span = static_cast<double>(this->y_hi_ - this->y_lo_);
    return std::clamp((std::log10(static_cast<double>(value)) - static_cast<double>(this->y_lo_)) / span, 0.05, 1.0);
  }

  static void appendElapsedAndEta(TerminalLine& line, const int pad, const FrameMetrics& frame) {
    if (line.remaining_ > 18) {
      line.appendSep(pad);
      line.appendText("Elapsed ", TerminalPalette::kMutedFg);
      line.appendText(TuiFormat::formatDuration(frame.active_wall_s_), TerminalPalette::kInkFg, true);
    }
    if (line.remaining_ > 15) {
      line.appendSep(pad);
      line.appendText("ETA ", TerminalPalette::kMutedFg);
      line.appendText(frame.eta_text_, TerminalPalette::kHighlightFg, true);
    }
  }

  void appendPrimaryStatusContent(TerminalLine& line, const FrameMetrics& frame) const {
    const int pad = (line.remaining_ >= 96) ? 2 : 1;

    line.appendSpaces(1);
    line.appendBadge(frame.badge_.glyph_, frame.badge_.label_, frame.badge_.fg_, frame.badge_.bg_);
    line.appendSpaces(pad);

    if (this->phase_ == PhaseEnum::Mesh) {
      line.appendText(this->mesh_ready_ ? "Topology synchronized" : "Preparing mesh...", TerminalPalette::kMutedFg);
      if (this->mesh_ready_ && line.remaining_ > 20) {
        line.appendSep(pad);
        line.appendText("Elapsed ", TerminalPalette::kMutedFg);
        line.appendText(TuiFormat::formatDuration(this->mesh_elapsed_s_), TerminalPalette::kInkFg, true);
      }
      return;
    }

    if (this->phase_ == PhaseEnum::Solver || this->phase_ == PhaseEnum::SolverFinished) {
      const Real sim_time =
          computeSimulationTime(this->time_start_, this->delta_time_, this->iteration_start_, this->current_step_);
      line.appendText("t ", TerminalPalette::kMutedFg);
      line.appendText(std::format("{:.3e}", sim_time), TerminalPalette::kInkFg, true);
      if (line.remaining_ > 14) {
        line.appendSep(pad);
        line.appendText("dt ", TerminalPalette::kMutedFg);
        line.appendText(std::format("{:.2e}", this->delta_time_), TerminalPalette::kInkFg);
      }
      CommandLineTui::appendElapsedAndEta(line, pad, frame);
      if (frame.cur_rate_ > 0.0 && line.remaining_ > 16) {
        const std::string latency = TuiFormat::formatStepLatency(frame.cur_rate_);
        if (!latency.empty()) {
          line.appendSep(pad);
          line.appendText(latency, TerminalPalette::kInkFg);
        }
      }
      if (this->dof_number_ > 0 && frame.cur_rate_ > 0.0 && line.remaining_ > 18) {
        const std::string dof_rate = TuiFormat::formatDofRate(frame.cur_rate_ * static_cast<double>(this->dof_number_));
        if (!dof_rate.empty()) {
          line.appendSep(pad);
          line.appendText(dof_rate, TerminalPalette::kAccentResidual, true);
        }
      }
      return;
    }

    if (this->phase_ == PhaseEnum::View) {
      line.appendText("Exporting VTU fields", TerminalPalette::kMutedFg);
      CommandLineTui::appendElapsedAndEta(line, pad, frame);
    } else {
      line.appendText("Pipeline complete", TerminalPalette::kGoodFg, true);
      if (line.remaining_ > 18) {
        line.appendSep(pad);
        line.appendText("Total ", TerminalPalette::kMutedFg);
        line.appendText(
            TuiFormat::formatDuration(this->mesh_elapsed_s_ + this->solver_elapsed_s_ + this->view_elapsed_s_),
            TerminalPalette::kGoodFg, true);
      }
    }
    if (frame.view_rate_ > 0.0 && line.remaining_ > 16) {
      line.appendSep(pad);
      line.appendText(std::format("{} snap/s", TuiFormat::formatCompactRate(frame.view_rate_)),
                      TerminalPalette::kWarnFg, true);
    }
  }

  void appendHeaderCard(const LayoutMetrics& layout, const FrameMetrics& frame) {
    TerminalBox::appendTopBorder(this->frame_buffer_, layout.width_, TerminalPalette::kBoxHeader, this->color_mode_,
                                 "SubrosaDG", this->case_name_, this->device_name_);
    this->frame_buffer_.append("\033[K\n");

    {
      TerminalBox::Row line{this->frame_buffer_, layout.width_, TerminalPalette::kBoxHeader, this->color_mode_, true};
      this->appendPrimaryStatusContent(line, frame);
    }
    this->frame_buffer_.append("\033[K\n");

    const std::string left_footer =
        layout.show_side_panel_
            ? std::string{}
            : std::format("{}D P{} {} | {} elems | {}", SimulationControl::kDimension,
                          SimulationControl::kPolynomialOrder, getEquationModelShortName<SimulationControl>(),
                          TuiFormat::formatIntWithCommas(this->volume_element_number_), kPrecisionShortName);

    TerminalBox::appendBottomBorder(this->frame_buffer_, layout.width_, TerminalPalette::kBoxHeader, this->color_mode_,
                                    left_footer);
    this->frame_buffer_.append("\033[K\n");
  }

  void appendResidualCardRow(const int local_row, const LayoutMetrics& layout, const FrameMetrics& frame,
                             const std::span<const RgbColor> palette_span,
                             const Eigen::Vector<Real, kVariableNumber>& latest_residual, const int residual_step) {
    const int outer_w = layout.left_outer_w_;
    const int inner_w = outer_w - 2;

    if (local_row == 0) {
      TerminalBox::appendTopBorder(this->frame_buffer_, outer_w, TerminalPalette::kBoxResidual, this->color_mode_,
                                   "residual (log10)");
      return;
    }
    if (local_row == layout.residual_h_ - 1) {
      const std::string left_pill = std::format("step [{}..{}]", TuiFormat::formatAxisStep(frame.x_min_),
                                                TuiFormat::formatAxisStep(frame.x_max_));
      const std::string right_pill =
          std::format("span {} dec | {}..{}", this->y_hi_ - this->y_lo_, TuiFormat::formatDecade(this->y_lo_),
                      TuiFormat::formatDecade(this->y_hi_));
      TerminalBox::appendBottomBorder(this->frame_buffer_, outer_w, TerminalPalette::kBoxResidual, this->color_mode_,
                                      left_pill, right_pill);
      return;
    }

    int content_row = local_row - 1;
    if (layout.show_inline_legend_) {
      if (content_row == 0) {
        TerminalBox::Row line{this->frame_buffer_, outer_w, TerminalPalette::kBoxResidual, this->color_mode_};
        line.appendSpaces(1);
        for (int v = 0; v < kVariableNumber; v++) {
          if (v > 0) {
            line.appendSpaces(2);
          }
          const RgbColor vc = getConservedVariableRgb<SimulationControl>(v);
          line.appendGlyph("■", 1, vc);
          line.appendSpaces(1);
          line.appendText(getConservedVariableName<SimulationControl>(v), vc, true);
          if (residual_step >= 0 && line.remaining_ >= 9) {
            line.appendSpaces(1);
            const Real val = latest_residual(v);
            if (std::isfinite(val)) {
              line.appendText(std::format("{:.1e}", val), TerminalPalette::kInkFg);
            } else {
              line.appendText(formatNonfiniteValue(val), TerminalPalette::kBadFg, true);
            }
          }
        }
        return;
      }
      content_row--;
    }

    TerminalBox::appendSideEdge(this->frame_buffer_, TerminalPalette::kBoxResidual, this->color_mode_);
    if (frame.can_plot_ && content_row < frame.plot_h_) {
      const std::size_t row_idx = static_cast<std::size_t>(content_row);
      const bool has_tick = this->y_tick_row_has_label_[row_idx] != 0U;
      if (has_tick) {
        this->appendAxisTick(TuiFormat::formatDecade(this->y_tick_row_exponent_[row_idx]));
      } else {
        this->appendAxisBlank();
      }
      this->canvas_.appendRow(this->frame_buffer_, content_row, palette_span, this->color_mode_, has_tick,
                              TerminalPalette::kGridFg);
      this->frame_buffer_.push_back(' ');
    } else if (frame.can_plot_ && content_row == frame.plot_h_) {
      this->frame_buffer_.append("       ");
      TerminalPalette::appendFg(this->frame_buffer_, TerminalPalette::kDividerFg, this->color_mode_);
      this->frame_buffer_.append("└");
      for (int col = 0; col < frame.plot_w_; col++) {
        this->frame_buffer_.append(this->x_axis_has_tick_[static_cast<std::size_t>(col)] != 0U ? "┬" : "─");
      }
      this->frame_buffer_.push_back(' ');
    } else if (frame.can_plot_ && content_row == frame.plot_h_ + 1) {
      TerminalPalette::appendFg(this->frame_buffer_, TerminalPalette::kMutedFg, this->color_mode_);
      this->frame_buffer_.append(this->x_label_line_);
    } else {
      this->frame_buffer_.append(static_cast<std::size_t>(inner_w), ' ');
    }
    TerminalBox::appendSideEdge(this->frame_buffer_, TerminalPalette::kBoxResidual, this->color_mode_);
  }

  void appendThroughputCardRow(const int local_row, const LayoutMetrics& layout, const FrameMetrics& frame) {
    const int outer_w = layout.left_outer_w_;
    const int speed_plot_h = layout.throughput_h_ - 2;
    const int speed_plot_w = outer_w - 2 - kLeftAxisWidth - 1;
    const int rate_count = this->history_.rate_history_.size();

    if (local_row == 0) {
      const std::string right_pill =
          (rate_count > 0) ? std::format("cur {} | avg {} | max {} st/s", TuiFormat::formatCompactRate(frame.cur_rate_),
                                         TuiFormat::formatCompactRate(frame.avg_rate_),
                                         TuiFormat::formatCompactRate(this->history_.rate_max_))
                           : "waiting for samples";
      const std::string_view title = (this->phase_ == PhaseEnum::View || this->phase_ == PhaseEnum::ViewFinished)
                                         ? "throughput (solver)"
                                         : "throughput (st/s)";
      TerminalBox::appendTopBorder(this->frame_buffer_, outer_w, TerminalPalette::kBoxThroughput, this->color_mode_,
                                   title, {}, right_pill);
      return;
    }

    if (local_row == layout.throughput_h_ - 1) {
      const std::string left_pill =
          (rate_count > 0) ? std::format("recent {} samples", rate_count) : "no rate samples yet";
      const std::string right_pill =
          (rate_count > 0) ? std::format("min {} st/s", TuiFormat::formatCompactRate(this->history_.rate_min_)) : "";
      TerminalBox::appendBottomBorder(this->frame_buffer_, outer_w, TerminalPalette::kBoxThroughput, this->color_mode_,
                                      left_pill, right_pill);
      return;
    }

    TerminalBox::appendSideEdge(this->frame_buffer_, TerminalPalette::kBoxThroughput, this->color_mode_);
    const int plot_row = local_row - 1;
    const int mid_row = speed_plot_h / 2;
    const bool is_top = (plot_row == 0);
    const bool is_mid = (plot_row == mid_row);
    const bool is_bot = (plot_row == speed_plot_h - 1);
    const bool has_tick = is_top || is_mid || is_bot;

    if (has_tick && rate_count > 0) {
      double tick_val = this->speed_y_min_;
      if (is_top) {
        tick_val = this->speed_y_max_;
      } else if (is_mid) {
        const double mid_frac = 1.0 - static_cast<double>(mid_row) / static_cast<double>(std::max(speed_plot_h - 1, 1));
        tick_val = this->speed_y_min_ + (this->speed_y_max_ - this->speed_y_min_) * mid_frac;
      }
      this->appendAxisTick(TuiFormat::formatCompactRate(tick_val));
    } else if (has_tick) {
      std::string_view fallback_tick{"0"};
      if (is_top) {
        fallback_tick = "10";
      } else if (is_mid) {
        fallback_tick = "5";
      }
      this->appendAxisTick(fallback_tick);
    } else {
      this->appendAxisBlank();
    }

    if (rate_count > 0) {
      const RgbColor trace_color = TerminalPalette::kSpeedTraceColor;
      this->speed_canvas_.appendRow(this->frame_buffer_, plot_row, std::span<const RgbColor>{&trace_color, 1UZ},
                                    this->color_mode_, has_tick, TerminalPalette::kGridFg);
    } else if (is_mid) {
      TerminalLine empty_plot{this->frame_buffer_, this->color_mode_, speed_plot_w};
      empty_plot.appendSpaces(2);
      empty_plot.appendText("Waiting for solver throughput samples...", TerminalPalette::kSubtleFg);
      empty_plot.padToEnd();
    } else {
      this->frame_buffer_.append(static_cast<std::size_t>(speed_plot_w), ' ');
    }
    this->frame_buffer_.push_back(' ');
    TerminalBox::appendSideEdge(this->frame_buffer_, TerminalPalette::kBoxThroughput, this->color_mode_);
  }

  void appendVariablesCardRow(const int local_row, const LayoutMetrics& layout, const FrameMetrics& frame,
                              const Eigen::Vector<Real, kVariableNumber>& latest_residual, const int residual_step) {
    const int outer_w = layout.side_outer_w_;
    if (local_row == 0) {
      TerminalBox::appendTopBorder(this->frame_buffer_, outer_w, TerminalPalette::kBoxVariables, this->color_mode_,
                                   "variables");
      return;
    }
    if (local_row == layout.r1_h_ - 1) {
      TerminalBox::appendBottomBorder(this->frame_buffer_, outer_w, TerminalPalette::kBoxVariables, this->color_mode_);
      return;
    }

    const int content_row = local_row - 1;
    TerminalBox::Row line{this->frame_buffer_, outer_w, TerminalPalette::kBoxVariables, this->color_mode_};

    if (layout.tall_vars_) {
      const int var_index = content_row / 2;
      if (var_index >= kVariableNumber) {
        return;
      }
      const RgbColor var_color = getConservedVariableRgb<SimulationControl>(var_index);
      const Real peak = this->history_.historical_max_(var_index);
      if (content_row % 2 == 0) {
        CommandLineTui::appendVariablePrefix(line, var_index, 1);
        if (residual_step < 0) {
          line.appendText("--", TerminalPalette::kSubtleFg);
          return;
        }
        const Real value = latest_residual(var_index);
        CommandLineTui::appendResidualValue(line, value, 8);
        line.appendSpaces(1);
        CommandLineTui::appendDecadeDrop(line, peak, value);
        line.appendSpaces(std::max(1, line.remaining_ - 2));
        CommandLineTui::appendTrendGlyph(line, frame.trends_[static_cast<std::size_t>(var_index)]);
      } else {
        line.appendSpaces(3);
        const std::string peak_text =
            (peak > 0.0_r && std::isfinite(peak)) ? std::format("pk {:.1e}", peak) : "pk   --   ";
        const int bar_w = std::max(line.remaining_ - static_cast<int>(peak_text.size()) - 3, 4);
        const double frac = (residual_step >= 0) ? this->computeResidualMeterFraction(latest_residual(var_index)) : 0.0;
        line.appendMonoMeter(bar_w, frac, var_color);
        line.appendSpaces(2);
        line.appendText(peak_text, TerminalPalette::kMutedFg, false, false);
      }
      return;
    }

    // Compact 1-row-per-variable mode for medium/short terminals.
    if (content_row < kVariableNumber) {
      const RgbColor var_color = getConservedVariableRgb<SimulationControl>(content_row);
      CommandLineTui::appendVariablePrefix(line, content_row, 1);
      if (residual_step < 0) {
        line.appendText("--", TerminalPalette::kSubtleFg);
        return;
      }
      const Real value = latest_residual(content_row);
      CommandLineTui::appendResidualValue(line, value, 8);
      const int bar_w = line.remaining_ - 4;
      if (bar_w >= 4) {
        line.appendSpaces(1);
        line.appendMonoMeter(bar_w, this->computeResidualMeterFraction(value), var_color);
        line.appendSpaces(1);
      } else {
        line.appendSpaces(std::max(0, line.remaining_ - 2));
      }
      CommandLineTui::appendTrendGlyph(line, frame.trends_[static_cast<std::size_t>(content_row)]);
    }
  }

  void appendConvergenceCardRow(const int local_row, const LayoutMetrics& layout, const FrameMetrics& frame,
                                const Eigen::Vector<Real, kVariableNumber>& latest_residual, const int residual_step) {
    const int outer_w = layout.side_outer_w_;
    if (local_row == 0) {
      TerminalBox::appendTopBorder(this->frame_buffer_, outer_w, TerminalPalette::kBoxStats, this->color_mode_,
                                   "convergence");
      return;
    }
    if (local_row == layout.r2_h_ - 1) {
      TerminalBox::appendBottomBorder(this->frame_buffer_, outer_w, TerminalPalette::kBoxStats, this->color_mode_);
      return;
    }

    const int content_row = local_row - 1;
    TerminalBox::Row line{this->frame_buffer_, outer_w, TerminalPalette::kBoxStats, this->color_mode_, true};
    switch (content_row) {
    case 0: {
      line.appendKeyLabel("GeoAvg", 8);
      if (frame.geo_mean_.has_value()) {
        line.appendText(std::format("{:.2e}", *frame.geo_mean_), TerminalPalette::kInkFg, true, false);
      } else {
        line.appendText("--", TerminalPalette::kSubtleFg);
      }
      if (const std::optional<std::pair<std::string, RgbColor>> drop_badge =
              frame.geo_mean_
                  .and_then([&](const double geo_mean) -> std::optional<double> {
                    return TuiFormat::computeDecadeDrop(this->history_.geo_mean_max_, geo_mean);
                  })
                  .transform([](const double drop) -> std::pair<std::string, RgbColor> {
                    return {TuiFormat::formatDecadeDrop(drop), CommandLineTui::getDecadeDropColor(drop)};
                  });
          drop_badge.has_value() && line.remaining_ >= static_cast<int>(drop_badge->first.size()) + 2) {
        line.appendSpaces(2);
        line.appendText(drop_badge->first, drop_badge->second, false, false);
      }
      break;
    }
    case 1:
    case 2: {
      const int var_idx = (content_row == 1) ? frame.max_var_ : frame.min_var_;
      line.appendKeyLabel((content_row == 1) ? "Max cur" : "Min cur", 8);
      if (var_idx >= 0) {
        line.appendText(std::format("{:.2e}", latest_residual(var_idx)), TerminalPalette::kInkFg, true, false);
        line.appendSpaces(2);
        line.appendText(getConservedVariableName<SimulationControl>(var_idx),
                        getConservedVariableRgb<SimulationControl>(var_idx), true, false);
      } else {
        line.appendText("--", TerminalPalette::kSubtleFg);
      }
      break;
    }
    case 3:
    case 4: {
      const bool is_min = (content_row == 3);
      line.appendKeyLabel(is_min ? "All-min" : "All-max", 8);
      const int ext_step = is_min ? this->history_.global_min_step_ : this->history_.global_max_step_;
      const int ext_var = is_min ? this->history_.global_min_var_ : this->history_.global_max_var_;
      const Real ext_val = is_min ? this->history_.global_min_residual_ : this->history_.global_max_residual_;
      if (ext_step >= 0 && ext_var >= 0) {
        const RgbColor val_color = is_min ? TerminalPalette::kGoodFg : TerminalPalette::kInkFg;
        line.appendText(std::format("{:.2e}", ext_val), val_color, true, false);
        line.appendSpaces(1);
        line.appendText(getConservedVariableName<SimulationControl>(ext_var),
                        getConservedVariableRgb<SimulationControl>(ext_var), true, false);
        const std::string tag = TuiFormat::formatCompactStepTag(ext_step);
        if (line.remaining_ >= static_cast<int>(tag.size()) + 1) {
          line.appendSpaces(line.remaining_ - static_cast<int>(tag.size()));
          line.appendText(tag, TerminalPalette::kMutedFg, false, false);
        }
      } else {
        line.appendText("--", TerminalPalette::kSubtleFg);
      }
      break;
    }
    case 5:
      line.appendKeyLabel("Slope", 8);
      if (frame.mean_slope_per_1k_.has_value()) {
        const double slope = *frame.mean_slope_per_1k_;
        constexpr double kSlopeThreshold = ResidualHistory<kVariableNumber>::kTrendThreshold;
        RgbColor slope_col = TerminalPalette::kMutedFg;
        if (slope < -kSlopeThreshold) {
          slope_col = TerminalPalette::kGoodFg;
        } else if (slope > kSlopeThreshold) {
          slope_col = TerminalPalette::kBadFg;
        }
        const std::string slope_str = (std::abs(slope) < 0.005) ? "0.00 dec/1k" : std::format("{:+.2f} dec/1k", slope);
        line.appendText(slope_str, slope_col, true);
      } else {
        line.appendText("--", TerminalPalette::kSubtleFg);
      }
      break;
    case 6:
      line.appendKeyLabel("Trends", 8);
      if (residual_step >= 0) {
        line.appendText(std::format("{} ", frame.dec_count_), TerminalPalette::kGoodFg, true, false);
        CommandLineTui::appendTrendGlyph(line, TrendEnum::Decreasing);
        line.appendSpaces(2);
        line.appendText(std::format("{} ", frame.stag_count_), TerminalPalette::kWarnFg, true, false);
        CommandLineTui::appendTrendGlyph(line, TrendEnum::Stagnant);
        line.appendSpaces(2);
        line.appendText(std::format("{} ", frame.inc_count_), TerminalPalette::kBadFg, true, false);
        CommandLineTui::appendTrendGlyph(line, TrendEnum::Increasing);
      } else {
        line.appendText("--", TerminalPalette::kSubtleFg);
      }
      break;
    case 7:
      line.appendKeyLabel("Samples", 8);
      line.appendText(TuiFormat::formatIntWithCommas(this->history_.total_samples_), TerminalPalette::kInkFg, false,
                      false);
      if (line.remaining_ >= 9) {
        line.appendSpaces(2);
        line.appendText(std::format("({}/bkt)", this->history_.samples_per_bucket_), TerminalPalette::kMutedFg, false,
                        false);
      }
      break;
    default:
      break;
    }
  }

  static void appendStageRow(TerminalLine& line, const std::string_view glyph, const RgbColor& glyph_color,
                             const std::string_view name, const bool active, const double elapsed_s,
                             const std::string_view status_text, const RgbColor& status_color,
                             const bool status_bold = false) {
    line.appendSpaces(1);
    line.appendGlyph(glyph, 1, glyph_color, active);
    line.appendSpaces(1);
    line.appendText(name, active ? TerminalPalette::kInkFg : TerminalPalette::kSubtleFg, active, false);
    line.appendSpaces(1);
    line.appendText(active ? TuiFormat::formatDuration(elapsed_s) : "--:--:--",
                    active ? TerminalPalette::kMutedFg : TerminalPalette::kSubtleFg, false, false);
    const int status_cols = TerminalLine::utf8DisplayWidth(status_text);
    if (line.remaining_ >= status_cols + 1) {
      line.appendSpaces(line.remaining_ - status_cols);
      line.appendText(status_text, status_color, status_bold, false);
    } else if (line.remaining_ > 1) {
      line.appendSpaces(1);
      line.appendText(status_text, status_color, status_bold);
    }
  }

  void appendPipelineCardRow(const int local_row, const LayoutMetrics& layout, const FrameMetrics& frame) {
    const int outer_w = layout.side_outer_w_;
    if (local_row == 0) {
      TerminalBox::appendTopBorder(this->frame_buffer_, outer_w, TerminalPalette::kBoxPipeline, this->color_mode_,
                                   "pipeline & case");
      return;
    }
    if (local_row == layout.r3_h_ - 1) {
      TerminalBox::appendBottomBorder(this->frame_buffer_, outer_w, TerminalPalette::kBoxPipeline, this->color_mode_);
      return;
    }

    const int content_row = local_row - 1;
    const int inner_h = layout.r3_h_ - 2;
    const bool expanded_case = (inner_h >= 12);
    TerminalBox::Row line{this->frame_buffer_, outer_w, TerminalPalette::kBoxPipeline, this->color_mode_, true};

    if (content_row == 0) {
      CommandLineTui::appendStageRow(line, this->mesh_ready_ ? "✓" : "●",
                                     this->mesh_ready_ ? TerminalPalette::kGoodFg : TerminalPalette::kHighlightFg,
                                     "Mesh ", true, this->mesh_elapsed_s_, this->mesh_ready_ ? "done" : "building",
                                     this->mesh_ready_ ? TerminalPalette::kGoodFg : TerminalPalette::kHighlightFg,
                                     !this->mesh_ready_);
      return;
    }
    if (content_row == 1) {
      std::string_view glyph = "○";
      RgbColor color = TerminalPalette::kSubtleFg;
      std::string_view status = "pending";
      bool status_bold = false;
      if (this->solver_failed_) {
        glyph = "✗";
        color = TerminalPalette::kBadFg;
        status = "failed";
        status_bold = true;
      } else if (this->solver_completed_) {
        glyph = "✓";
        color = TerminalPalette::kGoodFg;
        status = "done";
      } else if (this->solver_started_) {
        glyph = "●";
        color = TerminalPalette::kAccentResidual;
        status = "running";
        status_bold = true;
      }
      CommandLineTui::appendStageRow(line, glyph, color, "Solve", this->solver_started_, frame.solver_wall_s_, status,
                                     color, status_bold);
      return;
    }
    if (content_row == 2) {
      std::string_view glyph = "○";
      RgbColor color = TerminalPalette::kSubtleFg;
      std::string status = "pending";
      bool status_bold = false;
      if (this->view_completed_) {
        glyph = "✓";
        color = TerminalPalette::kGoodFg;
        status = std::format("{} snaps", this->snapshot_total_);
      } else if (this->view_started_) {
        glyph = "●";
        color = TerminalPalette::kWarnFg;
        status = std::format("{}/{} snaps", this->snapshot_completed_, this->snapshot_total_);
        status_bold = true;
      }
      CommandLineTui::appendStageRow(line, glyph, color, "View ", this->view_started_, frame.view_wall_s_, status,
                                     color, status_bold);
      return;
    }
    if (content_row == 3) {
      line.appendSpaces(1);
      line.appendDividerRule(line.remaining_, TerminalPalette::kDividerFg);
      return;
    }

    enum class CaseFieldEnum : std::uint8_t {
      Scheme,
      Flux,
      CompactScheme,
      Integr,
      Mesh,
      Nodes,
      Dofs,
      CompactNodes,
      Build,
      Output,
    };
    static constexpr std::array<CaseFieldEnum, 8> kExpandedCaseFields{
        CaseFieldEnum::Scheme, CaseFieldEnum::Flux, CaseFieldEnum::Integr, CaseFieldEnum::Mesh,
        CaseFieldEnum::Nodes,  CaseFieldEnum::Dofs, CaseFieldEnum::Build,  CaseFieldEnum::Output,
    };
    // Compact 6-row Case section for 3D (5 vars) or shorter terminals so Output is never dropped.
    static constexpr std::array<CaseFieldEnum, 6> kCompactCaseFields{
        CaseFieldEnum::CompactScheme, CaseFieldEnum::Integr, CaseFieldEnum::Mesh,
        CaseFieldEnum::CompactNodes,  CaseFieldEnum::Build,  CaseFieldEnum::Output,
    };

    const std::span<const CaseFieldEnum> fields = expanded_case ? std::span<const CaseFieldEnum>{kExpandedCaseFields}
                                                                : std::span<const CaseFieldEnum>{kCompactCaseFields};
    const int case_row = content_row - 4;
    if (case_row < 0 || case_row >= static_cast<int>(fields.size())) {
      return;
    }

    switch (fields[static_cast<std::size_t>(case_row)]) {
    case CaseFieldEnum::Scheme:
      line.appendKeyLabel("Scheme", 8);
      line.appendText(std::format("{}D P{} {}", SimulationControl::kDimension, SimulationControl::kPolynomialOrder,
                                  getEquationModelShortName<SimulationControl>()),
                      TerminalPalette::kInkFg, true);
      break;
    case CaseFieldEnum::Flux: {
      line.appendKeyLabel("Flux", 8);
      const std::string_view conv = getConvectiveFluxShortName<SimulationControl>();
      const std::string_view visc = getViscousFluxShortName<SimulationControl>();
      if (!visc.empty()) {
        line.appendText(std::format("{} / {}", conv, visc), TerminalPalette::kInkFg);
      } else {
        line.appendText(conv, TerminalPalette::kInkFg);
      }
      break;
    }
    case CaseFieldEnum::CompactScheme: {
      line.appendKeyLabel("Scheme", 8);
      const std::string_view eq = getEquationModelShortName<SimulationControl>();
      const std::string_view conv = getConvectiveFluxShortName<SimulationControl>();
      const std::string_view visc = getViscousFluxShortName<SimulationControl>();
      if (!visc.empty()) {
        line.appendText(std::format("{}D P{} {} {}/{}", SimulationControl::kDimension,
                                    SimulationControl::kPolynomialOrder, eq, conv, visc),
                        TerminalPalette::kInkFg, true);
      } else {
        line.appendText(
            std::format("{}D P{} {} {}", SimulationControl::kDimension, SimulationControl::kPolynomialOrder, eq, conv),
            TerminalPalette::kInkFg, true);
      }
      break;
    }
    case CaseFieldEnum::Integr:
      line.appendKeyLabel("Integr.", 8);
      line.appendText(getTimeIntegrationShortName<SimulationControl>(), TerminalPalette::kInkFg);
      if (this->cfl_ > 0.0_r) {
        line.appendDotSep(1);
        line.appendText(std::format("CFL {:.2f}", this->cfl_), TerminalPalette::kInkFg);
      }
      break;
    case CaseFieldEnum::Mesh:
      line.appendKeyLabel("Mesh", 8);
      line.appendText(std::format("{} elems", TuiFormat::formatIntWithCommas(this->volume_element_number_)),
                      TerminalPalette::kTitleFg, true);
      break;
    case CaseFieldEnum::Nodes:
      line.appendKeyLabel("Nodes", 8);
      line.appendText(TuiFormat::formatIntWithCommas(this->node_number_), TerminalPalette::kInkFg);
      break;
    case CaseFieldEnum::Dofs:
      line.appendKeyLabel("DOFs", 8);
      line.appendText(TuiFormat::formatIntWithCommas(this->dof_number_), TerminalPalette::kInkFg);
      break;
    case CaseFieldEnum::CompactNodes:
      line.appendKeyLabel("Nodes", 8);
      line.appendText(TuiFormat::formatIntWithCommas(this->node_number_), TerminalPalette::kInkFg);
      if (this->dof_number_ > 0) {
        line.appendDotSep(1);
        line.appendText(std::format("{} DOFs", TuiFormat::formatCompactCount(this->dof_number_)),
                        TerminalPalette::kInkFg);
      }
      break;
    case CaseFieldEnum::Build:
      line.appendKeyLabel("Build", 8);
      line.appendText(TuiFormat::buildShortVersion(), TerminalPalette::kMutedFg);
      if (!kSubrosaDGBuildType.empty()) {
        line.appendDotSep(1);
        line.appendText(kSubrosaDGBuildType, TerminalPalette::kMutedFg);
      }
      line.appendDotSep(1);
      line.appendText(kPrecisionShortName, TerminalPalette::kMutedFg);
      break;
    case CaseFieldEnum::Output:
      line.appendKeyLabel("Output", 8);
      line.appendText(TuiFormat::truncatePathKeepLeaf(this->activeShortOutputDirectory(), line.remaining_),
                      TerminalPalette::kSubtleFg, false, false);
      break;
    }
  }

  void appendProgressContent(TerminalLine& line, const FrameMetrics& frame) const {
    const bool is_view = (this->phase_ == PhaseEnum::View || this->phase_ == PhaseEnum::ViewFinished);
    const RgbColor grad_start = is_view ? TerminalPalette::kViewGradStart : TerminalPalette::kSolveGradStart;
    const RgbColor grad_mid = is_view ? TerminalPalette::kViewGradMid : TerminalPalette::kSolveGradMid;
    const RgbColor grad_end = is_view ? TerminalPalette::kViewGradEnd : TerminalPalette::kSolveGradEnd;

    const std::string pct_text = std::format("{:5.1f}%", frame.progress_fraction_ * 100.0);
    line.appendSpaces(1);

    const int bar_w = line.remaining_ - static_cast<int>(pct_text.size()) - 3;
    if (bar_w >= 4) {
      line.appendMeter(bar_w, frame.progress_fraction_, grad_start, grad_mid, grad_end);
      line.appendSpaces(2);
      line.appendText(pct_text, frame.badge_.fg_, true, false);
    } else {
      line.appendText(pct_text, frame.badge_.fg_, true);
    }
  }

  void appendProgressCard(const LayoutMetrics& layout, const FrameMetrics& frame) {
    const RgbColor border_color = frame.badge_.border_;
    std::string top_right_pill;
    if (this->phase_ == PhaseEnum::Mesh) {
      top_right_pill = std::format("Mesh | {} elems", TuiFormat::formatIntWithCommas(this->volume_element_number_));
    } else if (this->phase_ == PhaseEnum::Solver || this->phase_ == PhaseEnum::SolverFinished) {
      top_right_pill = std::format("Solve | {} / {} steps", TuiFormat::formatIntWithCommas(this->current_step_),
                                   TuiFormat::formatIntWithCommas(this->iteration_end_));
    } else {
      top_right_pill =
          std::format("View | {} / {} snapshots", TuiFormat::formatIntWithCommas(this->snapshot_completed_),
                      TuiFormat::formatIntWithCommas(this->snapshot_total_));
    }

    TerminalBox::appendTopBorder(this->frame_buffer_, layout.width_, border_color, this->color_mode_, "progress", {},
                                 top_right_pill);
    this->frame_buffer_.append("\033[K\n");

    {
      TerminalBox::Row line{this->frame_buffer_, layout.width_, border_color, this->color_mode_};
      this->appendProgressContent(line, frame);
    }
    this->frame_buffer_.append("\033[K\n");

    // Final row: omit trailing newline so the alternate screen never scrolls.
    TerminalBox::appendBottomBorder(this->frame_buffer_, layout.width_, border_color, this->color_mode_);
    this->frame_buffer_.append("\033[K");
  }

  void appendCompactFallback(const LayoutMetrics& layout, const FrameMetrics& frame) {
    TerminalBox::appendTopBorder(this->frame_buffer_, layout.width_, TerminalPalette::kBoxHeader, this->color_mode_,
                                 "SubrosaDG", this->case_name_);
    this->frame_buffer_.append("\033[K\n");

    {
      TerminalBox::Row line{this->frame_buffer_, layout.width_, TerminalPalette::kBoxHeader, this->color_mode_};
      this->appendPrimaryStatusContent(line, frame);
    }
    this->frame_buffer_.append("\033[K\n");

    const int extra_rows = std::max(layout.height_ - 4, 0);
    for (int r = 0; r < extra_rows; r++) {
      {
        TerminalBox::Row line{this->frame_buffer_, layout.width_, TerminalPalette::kBoxHeader, this->color_mode_};
        (void)line;
      }
      this->frame_buffer_.append("\033[K\n");
    }

    {
      TerminalBox::Row line{this->frame_buffer_, layout.width_, TerminalPalette::kBoxHeader, this->color_mode_};
      this->appendProgressContent(line, frame);
    }
    this->frame_buffer_.append("\033[K\n");

    TerminalBox::appendBottomBorder(this->frame_buffer_, layout.width_, TerminalPalette::kBoxHeader, this->color_mode_);
    this->frame_buffer_.append("\033[K");
  }

  void render(const Eigen::Vector<Real, kVariableNumber>& latest_residual, const int residual_step,
              const Clock::time_point now, const bool force) {
    if (!this->screen_.isActive() || (!force && !this->isRenderDue(now))) {
      return;
    }
    this->last_render_ = now;
    this->has_rendered_ = true;

    const TerminalScreen::Size term_size = TerminalScreen::querySize();
    const LayoutMetrics layout = this->computeLayout(std::max(term_size.width_, 4), std::max(term_size.height_, 4));

    this->updateVerticalRange();
    const FrameMetrics frame = this->computeFrameMetrics(layout, latest_residual, residual_step, now);

    if (frame.can_plot_) {
      const VerticalScale y_scale = this->computeVerticalScale(frame.plot_h_);
      this->rasterizeCurves(frame.plot_w_, frame.plot_h_, frame.x_min_, frame.x_max_, y_scale);
      this->prepareVerticalTicks(frame.plot_h_, y_scale);
      this->prepareHorizontalTicks(layout.left_outer_w_ - 2, frame.plot_w_, frame.x_min_, frame.x_max_);
    }
    if (layout.show_throughput_) {
      this->rasterizeThroughput(layout.left_outer_w_ - 2 - kLeftAxisWidth - 1, layout.throughput_h_ - 2);
    }

    static constexpr std::array<RgbColor, static_cast<std::size_t>(kVariableNumber)> kRgbPalette =
        CommandLineTui::getRgbPalette();
    const std::span<const RgbColor> palette_span{kRgbPalette};

    this->frame_buffer_.clear();
    this->frame_buffer_.append(TerminalScreen::kSyncOutputBegin);
    this->frame_buffer_.append("\033[H");
    TerminalPalette::appendCanvasInit(this->frame_buffer_, this->color_mode_);

    if (layout.compact_mode_) {
      this->appendCompactFallback(layout, frame);
    } else {
      this->appendHeaderCard(layout, frame);

      for (int row = 0; row < layout.middle_h_; row++) {
        if (layout.show_throughput_ && row >= layout.residual_h_) {
          this->appendThroughputCardRow(row - layout.residual_h_, layout, frame);
        } else {
          this->appendResidualCardRow(row, layout, frame, palette_span, latest_residual, residual_step);
        }

        if (layout.show_side_panel_) {
          if (row < layout.r1_h_) {
            this->appendVariablesCardRow(row, layout, frame, latest_residual, residual_step);
          } else if (layout.r2_h_ > 0 && row < layout.r1_h_ + layout.r2_h_) {
            this->appendConvergenceCardRow(row - layout.r1_h_, layout, frame, latest_residual, residual_step);
          } else if (layout.r3_h_ > 0) {
            this->appendPipelineCardRow(row - layout.r1_h_ - layout.r2_h_, layout, frame);
          }
        }
        this->frame_buffer_.append("\033[K\n");
      }

      this->appendProgressCard(layout, frame);
    }

    if (this->color_mode_ != ColorModeEnum::None) {
      this->frame_buffer_.append(kAnsiReset);
    }
    this->frame_buffer_.append(TerminalScreen::kSyncOutputEnd);
    TerminalScreen::writeFrame(this->frame_buffer_);
  }

  void printSummaryOnce(const Eigen::Vector<Real, kVariableNumber>& latest_residual, const int residual_step) {
    if (this->summary_printed_ || (!this->mesh_ready_ && !this->solver_started_ && !this->view_started_)) {
      return;
    }
    this->summary_printed_ = true;

    std::string summary;
    std::format_to(std::back_inserter(summary), "SubrosaDG {} | {} | {}D P{} | {} elems | {} | {}\n",
                   TuiFormat::buildVersionLabel(), this->case_name_.empty() ? "-" : this->case_name_,
                   SimulationControl::kDimension, SimulationControl::kPolynomialOrder,
                   TuiFormat::formatIntWithCommas(this->volume_element_number_), kPrecisionName, this->device_name_);

    if (this->solver_started_) {
      std::string_view status = "stopped";
      if (this->solver_failed_) {
        status = "failed (non-finite residual)";
      } else if (this->solver_completed_) {
        status = "completed";
      }
      const Real sim_time =
          computeSimulationTime(this->time_start_, this->delta_time_, this->iteration_start_, this->current_step_);
      std::format_to(std::back_inserter(summary), "Solver: {} | Step {}/{} (t={:.3e}, dt={:.2e}) | Wall {} | out: {}\n",
                     status, this->current_step_, this->iteration_end_, sim_time, this->delta_time_,
                     TuiFormat::formatDuration(this->solver_elapsed_s_), this->short_solver_output_dir_);
      if (residual_step >= 0) {
        std::format_to(std::back_inserter(summary), "Residual (step {}):", residual_step);
        for (int v = 0; v < kVariableNumber; v++) {
          const Real value = latest_residual(v);
          if (std::isfinite(value)) {
            std::format_to(std::back_inserter(summary), "  {}={:.2e}", getConservedVariableName<SimulationControl>(v),
                           value);
          } else {
            std::format_to(std::back_inserter(summary), "  {}={}", getConservedVariableName<SimulationControl>(v),
                           formatNonfiniteValue(value));
          }
        }
        summary.push_back('\n');
      }
    }

    if (this->view_started_) {
      const std::string_view status = this->view_completed_ ? "completed" : "stopped";
      std::format_to(std::back_inserter(summary), "View: {} | Snapshots {}/{} | Wall {} | out: {}\n", status,
                     this->snapshot_completed_, this->snapshot_total_, TuiFormat::formatDuration(this->view_elapsed_s_),
                     this->short_view_output_dir_);
    }

    std::print(std::cout, "{}", summary);
    std::cout.flush();
  }
};

template <typename SimulationControl>
struct CommandLine {
  using Clock = std::chrono::steady_clock;

  static constexpr std::chrono::seconds kProgressInterval{5};

  CommandLineEnum command_line_type_;
  Real delta_time_{0.0_r};
  Real time_start_{0.0_r};

  Clock::time_point run_start_{Clock::now()};
  Clock::time_point phase_start_{run_start_};
  Clock::time_point last_progress_{run_start_};
  int iteration_start_{0};
  int iteration_end_{0};
  int residual_step_{-1};
  int snapshot_total_{0};
  int snapshot_completed_{0};
  Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> latest_residual_{
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>::Zero()};
  std::filesystem::path output_directory_;
  std::filesystem::path solver_output_directory_;
  std::filesystem::path mesh_file_path_;
  std::optional<CommandLineTui<SimulationControl>> tui_;

  [[nodiscard]] static constexpr std::string_view getVariableName(const int index) {
    return getConservedVariableName<SimulationControl>(index);
  }

  [[nodiscard]] static std::string getResidualHeader() {
    std::string line = std::format("|{:^13}|", "Time");
    for (int i = 0; i < SimulationControl::kConservedVariableNumber; i++) {
      line += std::format("{:^13}|", CommandLine::getVariableName(i));
    }
    return line;
  }

  [[nodiscard]] static std::string getResidualLine(
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& residual, const Real time_value) {
    std::string line = std::format("|{:^13.5e}|", time_value);
    for (int i = 0; i < SimulationControl::kConservedVariableNumber; i++) {
      line += std::format("{:^13.5e}|", residual(i));
    }
    return line;
  }

  [[nodiscard]] static nlohmann::ordered_json getResidualJson(
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& residual) {
    nlohmann::ordered_json residual_json = nlohmann::ordered_json::object();
    for (int i = 0; i < SimulationControl::kConservedVariableNumber; i++) {
      const std::string variable_name{CommandLine::getVariableName(i)};
      if (std::isfinite(residual(i))) {
        residual_json[variable_name] = residual(i);
      } else {
        residual_json[variable_name] = nullptr;
      }
    }
    return residual_json;
  }

  [[nodiscard]] static nlohmann::ordered_json getNonfiniteResidualJson(
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& residual) {
    nlohmann::ordered_json nonfinite_json = nlohmann::ordered_json::object();
    for (int i = 0; i < SimulationControl::kConservedVariableNumber; i++) {
      if (!std::isfinite(residual(i))) {
        nonfinite_json[std::string{CommandLine::getVariableName(i)}] = formatNonfiniteValue(residual(i));
      }
    }
    return nonfinite_json;
  }

  [[nodiscard]] static double getElapsedSeconds(const Clock::time_point start_time) {
    return std::chrono::duration<double>(Clock::now() - start_time).count();
  }

  [[nodiscard]] bool isProgressDue() const { return Clock::now() - this->last_progress_ >= kProgressInterval; }

  void emitEvent(const std::string_view event, const nlohmann::ordered_json& payload) {
    nlohmann::ordered_json record = nlohmann::ordered_json::object({
        {"event", event},
        {"elapsed_s", CommandLine::getElapsedSeconds(this->run_start_)},
    });
    record.update(payload);
    std::println(std::cout, "{}", record.dump());
    std::cout.flush();
    this->last_progress_ = Clock::now();
  }

  [[nodiscard]] nlohmann::ordered_json getSolverEventJson(const int step) const {
    nlohmann::ordered_json event_json = nlohmann::ordered_json::object({
        {"step", step},
        {"step_end", this->iteration_end_},
        {"time", computeSimulationTime(this->time_start_, this->delta_time_, this->iteration_start_, step)},
        {"phase_elapsed_s", CommandLine::getElapsedSeconds(this->phase_start_)},
    });
    if (this->residual_step_ < 0) {
      event_json["residual_step"] = nullptr;
      event_json["residual"] = nullptr;
    } else {
      event_json["residual_step"] = this->residual_step_;
      event_json["residual"] = CommandLine::getResidualJson(this->latest_residual_);
    }
    return event_json;
  }

  [[nodiscard]] nlohmann::ordered_json getViewEventJson() const {
    return nlohmann::ordered_json::object({
        {"snapshots_completed", this->snapshot_completed_},
        {"snapshots_total", this->snapshot_total_},
        {"phase_elapsed_s", CommandLine::getElapsedSeconds(this->phase_start_)},
    });
  }

  void diagnostic(const std::string_view level, const std::string_view phase, const std::string_view code,
                  const std::string_view message) {
    if (this->command_line_type_ == CommandLineEnum::Agent) {
      this->emitEvent(level, nlohmann::ordered_json::object({
                                 {"phase", phase},
                                 {"code", code},
                                 {"message", message},
                             }));
    } else {
      if (this->command_line_type_ == CommandLineEnum::Tui && this->tui_.has_value()) {
        this->tui_->leaveAlternateScreen();
      }
      // Fatal diagnostics remain visible even when ordinary progress is disabled.
      std::println(std::cerr, "{} [{} / {}]: {}", level, phase, code, message);
      std::cerr.flush();
    }
  }

  void initializeMesh(const std::filesystem::path& mesh_file_path) {
    this->mesh_file_path_ = mesh_file_path;
    this->phase_start_ = Clock::now();
    if (this->command_line_type_ == CommandLineEnum::Tui && this->tui_.has_value()) {
      this->tui_->setMeshFile(mesh_file_path);
    } else if (this->command_line_type_ == CommandLineEnum::Agent) {
      this->emitEvent("mesh_started", nlohmann::ordered_json::object({{"mesh_file", mesh_file_path.string()}}));
    }
  }

  void finalizeMesh(const Isize node_number, const Isize volume_element_number, const Isize dof_number = 0) {
    if (this->command_line_type_ == CommandLineEnum::Tui && this->tui_.has_value()) {
      this->tui_->setMeshReady(node_number, volume_element_number, dof_number,
                               CommandLine::getElapsedSeconds(this->phase_start_));
      this->tui_->enterAlternateScreen();
      this->tui_->render(this->latest_residual_, this->residual_step_, Clock::now(), true);
    } else if (this->command_line_type_ == CommandLineEnum::Agent) {
      this->emitEvent("mesh_ready", nlohmann::ordered_json::object({
                                        {"mesh_file", this->mesh_file_path_.string()},
                                        {"dimension", SimulationControl::kDimension},
                                        {"polynomial_order", SimulationControl::kPolynomialOrder},
                                        {"nodes", node_number},
                                        {"volume_elements", volume_element_number},
                                        {"dofs", dof_number},
                                        {"phase_elapsed_s", CommandLine::getElapsedSeconds(this->phase_start_)},
                                    }));
    }
  }

  void initializeSolver(const TimeIntegration<SimulationControl>& time_integration, std::fstream& error_finout,
                        const int error_output_interval, const std::filesystem::path& output_directory = {}) {
    this->delta_time_ = time_integration.delta_time_;
    this->time_start_ = time_integration.time_start_;
    if constexpr (SimulationControl::kInitialCondition != InitialConditionEnum::LastStep) {
      std::println(
          error_finout, "{}\n{}", CommandLine::getResidualHeader(),
          CommandLine::getResidualLine(Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>::Zero(),
                                       time_integration.time_start_));
    }
    this->phase_start_ = Clock::now();
    this->iteration_start_ = time_integration.iteration_start_;
    this->iteration_end_ = time_integration.iteration_end_;
    this->residual_step_ = -1;
    this->output_directory_ = output_directory;
    this->solver_output_directory_ = output_directory;
    if (this->command_line_type_ == CommandLineEnum::Tui && this->tui_.has_value()) {
      this->tui_->enterAlternateScreen();
      this->tui_->initializeSolver(time_integration.iteration_start_, time_integration.iteration_end_,
                                   time_integration.delta_time_, time_integration.time_start_, error_output_interval,
                                   output_directory, this->phase_start_,
                                   time_integration.courant_friedrichs_lewy_number_);
      this->tui_->render(this->latest_residual_, this->residual_step_, this->phase_start_, true);
    } else if (this->command_line_type_ == CommandLineEnum::Agent) {
      this->emitEvent("solver_started", nlohmann::ordered_json::object({
                                            {"step_start", time_integration.iteration_start_},
                                            {"step_end", time_integration.iteration_end_},
                                            {"dt", time_integration.delta_time_},
                                            {"output_directory", output_directory.string()},
                                            {"error_file", (output_directory / "error.txt").string()},
                                            {"progress_interval_s", kProgressInterval.count()},
                                        }));
    }
  }

  void updateSolver(const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& residual,
                    std::fstream& error_finout, const int step) {
    const Real time_value = computeSimulationTime(this->time_start_, this->delta_time_, this->iteration_start_, step);
    std::println(error_finout, "{}", CommandLine::getResidualLine(residual, time_value));
    if (this->command_line_type_ == CommandLineEnum::Tui && this->tui_.has_value()) {
      this->latest_residual_ = residual;
      this->residual_step_ = step;
      const Clock::time_point now = Clock::now();
      this->tui_->recordSample(step, residual, now);
      this->tui_->render(this->latest_residual_, this->residual_step_, now, false);
    } else if (this->command_line_type_ == CommandLineEnum::Agent) {
      this->latest_residual_ = residual;
      this->residual_step_ = step;
      if (this->isProgressDue()) {
        this->emitEvent("solver_progress", this->getSolverEventJson(step));
      }
    }
  }

  void reportNonfiniteResidual(const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& residual,
                               const int step) {
    if (this->command_line_type_ == CommandLineEnum::Agent) {
      this->emitEvent("error", nlohmann::ordered_json::object({
                                   {"phase", "solver"},
                                   {"code", "nonfinite_residual"},
                                   {"message", "Non-finite residual detected"},
                                   {"step", step},
                                   {"variables", CommandLine::getNonfiniteResidualJson(residual)},
                               }));
    } else {
      if (this->command_line_type_ == CommandLineEnum::Tui) {
        this->latest_residual_ = residual;
        this->residual_step_ = step;
      }
      this->diagnostic("error", "solver", "nonfinite_residual", std::format("Non-finite residual at step {}", step));
    }
  }

  void finalizeSolver(const int step, const bool completed) {
    if (this->command_line_type_ == CommandLineEnum::Tui && this->tui_.has_value()) {
      this->tui_->finalizeSolver(step, completed, CommandLine::getElapsedSeconds(this->phase_start_));
      if (completed) {
        this->tui_->render(this->latest_residual_, this->residual_step_, Clock::now(), true);
      } else {
        this->tui_->leaveAlternateScreen();
        this->tui_->printSummaryOnce(this->latest_residual_, this->residual_step_);
      }
    } else if (this->command_line_type_ == CommandLineEnum::Agent) {
      nlohmann::ordered_json event_json = this->getSolverEventJson(step);
      event_json["status"] = completed ? "completed" : "failed";
      event_json["reason"] = completed ? "reached_end" : "nonfinite_residual";
      event_json["error_file"] = (this->solver_output_directory_ / "error.txt").string();
      this->emitEvent("solver_finished", event_json);
    }
  }

  void initializeView(const int snapshot_total, const std::filesystem::path& output_directory = {}) {
    this->phase_start_ = Clock::now();
    this->snapshot_total_ = snapshot_total;
    this->snapshot_completed_ = 0;
    this->output_directory_ = output_directory;
    if (this->command_line_type_ == CommandLineEnum::Tui && this->tui_.has_value()) {
      this->tui_->enterAlternateScreen();
      this->tui_->initializeView(snapshot_total, output_directory, this->phase_start_);
      this->tui_->render(this->latest_residual_, this->residual_step_, this->phase_start_, true);
    } else if (this->command_line_type_ == CommandLineEnum::Agent) {
      this->emitEvent("view_started", nlohmann::ordered_json::object({
                                          {"snapshots_total", snapshot_total},
                                          {"output_directory", output_directory.string()},
                                      }));
    }
  }

  void updateView() {
    if (this->command_line_type_ == CommandLineEnum::Tui && this->tui_.has_value()) {
      this->snapshot_completed_++;
      this->tui_->updateView(this->snapshot_completed_);
      const Clock::time_point now = Clock::now();
      this->tui_->render(this->latest_residual_, this->residual_step_, now, false);
    } else if (this->command_line_type_ == CommandLineEnum::Agent) {
      this->snapshot_completed_++;
      if (this->isProgressDue()) {
        this->emitEvent("view_progress", this->getViewEventJson());
      }
    }
  }

  void finalizeView() {
    if (this->command_line_type_ == CommandLineEnum::Tui && this->tui_.has_value()) {
      this->tui_->finalizeView(CommandLine::getElapsedSeconds(this->phase_start_));
      this->tui_->render(this->latest_residual_, this->residual_step_, Clock::now(), true);
    } else if (this->command_line_type_ == CommandLineEnum::Agent) {
      nlohmann::ordered_json event_json = this->getViewEventJson();
      event_json["status"] = "completed";
      event_json["output_directory"] = this->output_directory_.string();
      this->emitEvent("view_finished", event_json);
    }
  }

  explicit CommandLine(const CommandLineEnum command_line_type) : command_line_type_(command_line_type) {
    gmsh::option::setNumber("General.Terminal", 0);
    if (this->command_line_type_ == CommandLineEnum::Tui && !TerminalScreen::isInteractiveTerminal()) {
      this->command_line_type_ = CommandLineEnum::Agent;
    }
    if (this->command_line_type_ == CommandLineEnum::Tui) {
      this->tui_.emplace();
    } else if (this->command_line_type_ == CommandLineEnum::Agent) {
      gmsh::option::setNumber("General.Verbosity", 2);
      this->emitEvent("run_started", nlohmann::ordered_json::object({
                                         {"version", kSubrosaDGVersionString},
                                         {"build_type", kSubrosaDGBuildType},
                                         {"precision", kPrecisionName},
                                         {"device", kDevice.get_info<sycl::info::device::name>()},
                                     }));
    }
  }

  CommandLine(const CommandLine&) = delete ("CommandLine manages active terminal output state and cannot be copied.");
  CommandLine& operator=(const CommandLine&) =
      delete ("CommandLine manages active terminal output state and cannot be copied.");
  CommandLine(CommandLine&&) = delete ("CommandLine manages active terminal output state and cannot be moved.");
  CommandLine& operator=(CommandLine&&) =
      delete ("CommandLine manages active terminal output state and cannot be moved.");

  ~CommandLine() {
    try {
      if (this->command_line_type_ == CommandLineEnum::Tui && this->tui_.has_value()) {
        this->tui_->leaveAlternateScreen();
        this->tui_->printSummaryOnce(this->latest_residual_, this->residual_step_);
      }
    } catch (...) {  // NOLINT(bugprone-empty-catch) -- Destructors must not let TUI cleanup exceptions escape.
    }
  }
};

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_COMMAND_LINE_CPP_
