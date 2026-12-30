/**
 * @file TerminalCanvas.cpp
 * @brief The header file of SubrosaDG terminal screen, scientific light palette, Braille canvas, and box primitives.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2026-11-24
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_TERMINAL_CANVAS_CPP_
#define SUBROSA_DG_TERMINAL_CANVAS_CPP_

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace SubrosaDG {

inline constexpr std::string_view kAnsiReset{"\033[0m"};

enum class ColorModeEnum : std::uint8_t {
  None,
  Ansi16,
  Ansi256,
  TrueColor,
};

struct RgbColor {
  std::uint8_t r_{0U};
  std::uint8_t g_{0U};
  std::uint8_t b_{0U};
  std::uint8_t ansi256_{0U};
  std::uint8_t ansi16_{30U};

  [[nodiscard]] constexpr bool operator==(const RgbColor& other) const = default;
};

struct TerminalPalette {
  // Crisp paper-white scientific theme with restrained ink hierarchy and subtle themed card borders.
  static constexpr RgbColor kCanvasBg{.r_ = 255U, .g_ = 255U, .b_ = 255U, .ansi256_ = 231U, .ansi16_ = 107U};
  static constexpr RgbColor kInkFg{.r_ = 24U, .g_ = 33U, .b_ = 47U, .ansi256_ = 235U, .ansi16_ = 30U};
  static constexpr RgbColor kTitleFg{.r_ = 15U, .g_ = 23U, .b_ = 42U, .ansi256_ = 233U, .ansi16_ = 30U};
  static constexpr RgbColor kMutedFg{.r_ = 94U, .g_ = 107U, .b_ = 124U, .ansi256_ = 242U, .ansi16_ = 90U};
  static constexpr RgbColor kSubtleFg{.r_ = 136U, .g_ = 148U, .b_ = 166U, .ansi256_ = 246U, .ansi16_ = 90U};
  static constexpr RgbColor kDividerFg{.r_ = 186U, .g_ = 198U, .b_ = 214U, .ansi256_ = 250U, .ansi16_ = 37U};
  static constexpr RgbColor kGridFg{.r_ = 212U, .g_ = 221U, .b_ = 232U, .ansi256_ = 252U, .ansi16_ = 37U};
  static constexpr RgbColor kHighlightFg{.r_ = 29U, .g_ = 95U, .b_ = 167U, .ansi256_ = 25U, .ansi16_ = 34U};

  // Subtle low-chroma themed card borders (distinct panel identity without overpowering internal curves).
  static constexpr RgbColor kBoxHeader{.r_ = 114U, .g_ = 152U, .b_ = 196U, .ansi256_ = 110U, .ansi16_ = 34U};
  static constexpr RgbColor kBoxResidual{.r_ = 108U, .g_ = 168U, .b_ = 186U, .ansi256_ = 109U, .ansi16_ = 36U};
  static constexpr RgbColor kBoxThroughput{.r_ = 122U, .g_ = 160U, .b_ = 210U, .ansi256_ = 110U, .ansi16_ = 34U};
  static constexpr RgbColor kBoxVariables{.r_ = 152U, .g_ = 138U, .b_ = 192U, .ansi256_ = 140U, .ansi16_ = 35U};
  static constexpr RgbColor kBoxStats{.r_ = 118U, .g_ = 176U, .b_ = 142U, .ansi256_ = 114U, .ansi16_ = 32U};
  static constexpr RgbColor kBoxPipeline{.r_ = 188U, .g_ = 156U, .b_ = 126U, .ansi256_ = 180U, .ansi16_ = 33U};
  static constexpr RgbColor kBoxWarn{.r_ = 204U, .g_ = 154U, .b_ = 104U, .ansi256_ = 179U, .ansi16_ = 33U};
  static constexpr RgbColor kBoxFail{.r_ = 208U, .g_ = 122U, .b_ = 138U, .ansi256_ = 174U, .ansi16_ = 31U};

  // Matching deeper accent for active markers and highlights.
  static constexpr RgbColor kAccentResidual{.r_ = 14U, .g_ = 116U, .b_ = 144U, .ansi256_ = 30U, .ansi16_ = 36U};

  // Semantic status colors (WCAG AA+ contrast on white).
  static constexpr RgbColor kGoodFg{.r_ = 21U, .g_ = 128U, .b_ = 61U, .ansi256_ = 28U, .ansi16_ = 32U};
  static constexpr RgbColor kWarnFg{.r_ = 180U, .g_ = 83U, .b_ = 9U, .ansi256_ = 130U, .ansi16_ = 33U};
  static constexpr RgbColor kBadFg{.r_ = 190U, .g_ = 18U, .b_ = 60U, .ansi256_ = 160U, .ansi16_ = 31U};

  // Soft-tinted phase pill backgrounds and foregrounds.
  static constexpr RgbColor kBadgeMeshFg{.r_ = 3U, .g_ = 105U, .b_ = 161U, .ansi256_ = 25U, .ansi16_ = 34U};
  static constexpr RgbColor kBadgeMeshBg{.r_ = 224U, .g_ = 242U, .b_ = 254U, .ansi256_ = 195U, .ansi16_ = 106U};
  static constexpr RgbColor kBadgeSolveFg{.r_ = 21U, .g_ = 128U, .b_ = 61U, .ansi256_ = 28U, .ansi16_ = 32U};
  static constexpr RgbColor kBadgeSolveBg{.r_ = 220U, .g_ = 252U, .b_ = 231U, .ansi256_ = 194U, .ansi16_ = 102U};
  static constexpr RgbColor kBadgeViewFg{.r_ = 180U, .g_ = 83U, .b_ = 9U, .ansi256_ = 130U, .ansi16_ = 33U};
  static constexpr RgbColor kBadgeViewBg{.r_ = 254U, .g_ = 243U, .b_ = 199U, .ansi256_ = 230U, .ansi16_ = 103U};
  static constexpr RgbColor kBadgeDoneFg{.r_ = 4U, .g_ = 120U, .b_ = 87U, .ansi256_ = 29U, .ansi16_ = 32U};
  static constexpr RgbColor kBadgeDoneBg{.r_ = 209U, .g_ = 250U, .b_ = 229U, .ansi256_ = 194U, .ansi16_ = 102U};
  static constexpr RgbColor kBadgeFailFg{.r_ = 190U, .g_ = 18U, .b_ = 60U, .ansi256_ = 160U, .ansi16_ = 31U};
  static constexpr RgbColor kBadgeFailBg{.r_ = 255U, .g_ = 228U, .b_ = 230U, .ansi256_ = 224U, .ansi16_ = 101U};

  // High-contrast ink curve colors on white background.
  static constexpr RgbColor kVarRho{.r_ = 214U, .g_ = 40U, .b_ = 57U, .ansi256_ = 160U, .ansi16_ = 31U};
  static constexpr RgbColor kVarRhoU{.r_ = 29U, .g_ = 99U, .b_ = 220U, .ansi256_ = 26U, .ansi16_ = 34U};
  static constexpr RgbColor kVarRhoV{.r_ = 21U, .g_ = 128U, .b_ = 61U, .ansi256_ = 28U, .ansi16_ = 32U};
  static constexpr RgbColor kVarRhoW{.r_ = 194U, .g_ = 89U, .b_ = 0U, .ansi256_ = 166U, .ansi16_ = 33U};
  static constexpr RgbColor kVarEnergy{.r_ = 139U, .g_ = 47U, .b_ = 201U, .ansi256_ = 92U, .ansi16_ = 35U};

  // Smooth 3-stop progress gradients and throughput trace color calibrated for white paper background.
  static constexpr RgbColor kSolveGradStart{.r_ = 37U, .g_ = 99U, .b_ = 235U, .ansi256_ = 27U, .ansi16_ = 34U};
  static constexpr RgbColor kSolveGradMid{.r_ = 8U, .g_ = 145U, .b_ = 178U, .ansi256_ = 31U, .ansi16_ = 36U};
  static constexpr RgbColor kSolveGradEnd{.r_ = 22U, .g_ = 163U, .b_ = 74U, .ansi256_ = 28U, .ansi16_ = 32U};

  static constexpr RgbColor kViewGradStart{.r_ = 217U, .g_ = 119U, .b_ = 6U, .ansi256_ = 172U, .ansi16_ = 33U};
  static constexpr RgbColor kViewGradMid{.r_ = 13U, .g_ = 148U, .b_ = 136U, .ansi256_ = 30U, .ansi16_ = 36U};
  static constexpr RgbColor kViewGradEnd{.r_ = 22U, .g_ = 163U, .b_ = 74U, .ansi256_ = 28U, .ansi16_ = 32U};

  static constexpr RgbColor kSpeedTraceColor{.r_ = 37U, .g_ = 124U, .b_ = 196U, .ansi256_ = 32U, .ansi16_ = 34U};

  static void appendUint8(std::string& buffer, std::uint8_t value);
  [[nodiscard]] static std::uint8_t quantizeRgbTo256(std::uint8_t r, std::uint8_t g, std::uint8_t b);
  [[nodiscard]] static RgbColor interpolate3Stop(double t_raw, const RgbColor& start, const RgbColor& mid,
                                                 const RgbColor& end);
  static void appendColor(std::string& buffer, const RgbColor& color, ColorModeEnum mode, bool is_bg);
  static void appendFg(std::string& buffer, const RgbColor& color, ColorModeEnum mode);
  static void appendBg(std::string& buffer, const RgbColor& color, ColorModeEnum mode);
  static void appendBold(std::string& buffer, ColorModeEnum mode);
  static void appendNormalWeight(std::string& buffer, ColorModeEnum mode);
  static void appendCanvasInit(std::string& buffer, ColorModeEnum mode);
  static void appendRestoreCanvas(std::string& buffer, ColorModeEnum mode);
};

struct TerminalScreenSize {
  int width_{80};
  int height_{24};
};

struct TerminalScreen {
  static constexpr int kDefaultWidth = 80;
  static constexpr int kDefaultHeight = 24;
  static constexpr std::string_view kSyncOutputBegin{"\033[?2026h"};
  static constexpr std::string_view kSyncOutputEnd{"\033[?2026l"};

  bool active_{false};

  TerminalScreen() = default;
  TerminalScreen(const TerminalScreen&) =
      delete ("TerminalScreen is a scoped RAII guard for the terminal screen and cannot be copied.");
  TerminalScreen& operator=(const TerminalScreen&) =
      delete ("TerminalScreen is a scoped RAII guard for the terminal screen and cannot be copied.");
  TerminalScreen(TerminalScreen&&) =
      delete ("TerminalScreen is a scoped RAII guard for the terminal screen and cannot be moved.");
  TerminalScreen& operator=(TerminalScreen&&) =
      delete ("TerminalScreen is a scoped RAII guard for the terminal screen and cannot be moved.");
  ~TerminalScreen();

  [[nodiscard]] static ColorModeEnum detectColorMode();
  [[nodiscard]] static bool isInteractiveTerminal();
  [[nodiscard]] static TerminalScreenSize querySize();

  void enter();
  void leave();

  [[nodiscard]] bool isActive() const { return this->active_; }

  static void writeFrame(std::string_view frame);
};

struct BrailleCanvas {
  int width_{0};
  int height_{0};
  std::vector<std::uint8_t> cells_;
  std::vector<std::uint8_t> color_masks_;

  void resizeAndClear(int width, int height);

  [[nodiscard]] int dotWidth() const { return this->width_ * 2; }

  [[nodiscard]] int dotHeight() const { return this->height_ * 4; }

  void setDot(int x, int y, std::int8_t color_index);
  void drawVerticalSegment(int x, int y0, int y1, std::int8_t color_index);
  void appendRow(std::string& buffer, int row, std::span<const RgbColor> palette, ColorModeEnum mode, bool draw_grid,
                 const RgbColor& grid_color) const;
};

struct TerminalLine {
  std::string& buffer_;
  ColorModeEnum color_mode_;
  int remaining_;

  TerminalLine(std::string& buffer, ColorModeEnum color_mode, int width);

  [[nodiscard]] static int utf8DisplayWidth(std::string_view text);
  [[nodiscard]] static std::string_view utf8PrefixByCols(std::string_view text, int max_cols);
  [[nodiscard]] static std::string_view utf8SuffixByCols(std::string_view text, int max_cols);
  static int appendTruncatedText(std::string& buffer, std::string_view text, int max_cols, bool ellipsis = true);

  void appendSpaces(int count);
  void appendText(std::string_view text, const RgbColor& color = TerminalPalette::kInkFg, bool bold = false,
                  bool ellipsis = true);
  void appendFixedText(std::string_view text, int col_width, const RgbColor& color = TerminalPalette::kInkFg,
                       bool bold = false, bool ellipsis = true);
  void appendGlyph(std::string_view utf8_glyph, int cols, const RgbColor& color, bool bold = false);
  void appendSep(int pad = 2);
  void appendDotSep(int pad = 1);
  void appendKeyLabel(std::string_view key, int label_cols);
  void appendBadge(std::string_view glyph, std::string_view label, const RgbColor& fg, const RgbColor& bg);
  void appendMeterTail(int total_w, int filled);
  void appendMeter(int bar_w, double fraction, const RgbColor& start, const RgbColor& mid, const RgbColor& end);
  void appendMonoMeter(int bar_w, double fraction, const RgbColor& fill_color);
  void appendDividerRule(int count, const RgbColor& color = TerminalPalette::kDividerFg);
  void padToEnd();
};

struct TerminalBoxRow : TerminalLine {
  RgbColor border_color_;
  bool right_pad_;

  TerminalBoxRow(std::string& buffer, int outer_w, const RgbColor& border_color, ColorModeEnum mode,
                 bool right_pad = false);
  TerminalBoxRow(const TerminalBoxRow&) =
      delete ("TerminalBoxRow is a scoped RAII row guard referencing a frame buffer and cannot be copied.");
  TerminalBoxRow& operator=(const TerminalBoxRow&) =
      delete ("TerminalBoxRow is a scoped RAII row guard referencing a frame buffer and cannot be copied.");
  TerminalBoxRow(TerminalBoxRow&&) =
      delete ("TerminalBoxRow is a scoped RAII row guard referencing a frame buffer and cannot be moved.");
  TerminalBoxRow& operator=(TerminalBoxRow&&) =
      delete ("TerminalBoxRow is a scoped RAII row guard referencing a frame buffer and cannot be moved.");
  ~TerminalBoxRow();
};

struct TerminalBox {
  static void appendSideEdge(std::string& buffer, const RgbColor& border_color, ColorModeEnum mode);
  static void appendTopBorder(std::string& buffer, int outer_w, const RgbColor& border_color, ColorModeEnum mode,
                              std::string_view title, std::string_view secondary_pill = {},
                              std::string_view right_pill = {});
  static void appendBottomBorder(std::string& buffer, int outer_w, const RgbColor& border_color, ColorModeEnum mode,
                                 std::string_view left_pill = {}, std::string_view right_pill = {});
};

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_TERMINAL_CANVAS_CPP_
