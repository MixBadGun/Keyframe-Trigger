#include "KTrigger.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

static PF_FpLong SequenceState(std::int64_t index, A_long count, bool reverse, bool skipEnds)
{
	if (count <= 0) return static_cast<PF_FpLong>(index);
	if (count == 1) return 0;
	if (!reverse) return static_cast<PF_FpLong>(index % count);

	const A_long period = skipEnds ? 2 * count - 2 : 2 * count;
	const A_long step = static_cast<A_long>(index % period);
	return step < count ? step : period - step - (skipEnds ? 0 : 1);
}

struct Transform {
	PF_FpLong scale, singleScale, angle, dx, dy;

	bool usesState() const {
		return singleScale != 1 || angle != 0 || dx != 0 || dy != 0;
	}
};

// Row vectors, pre-multiplied in the same order as the original 2.5.x transforms.
static PF_FloatMatrix CloneMatrix(const Transform& tr, PF_FpLong state, bool flip,
	PF_FpLong rotateScale, PF_FpLong anchorX, PF_FpLong anchorY, PF_FpLong angleOffset = 0)
{
	const PF_FpLong scale = tr.singleScale == 1 ? tr.scale : tr.scale * std::pow(tr.singleScale, state);
	const PF_FpLong sx = flip ? -scale : scale;
	const PF_FpLong theta = (tr.angle * state + angleOffset) * (PF_PI / 180.0);
	const PF_FpLong c = theta == 0 ? 1 : std::cos(theta);
	const PF_FpLong s = theta == 0 ? 0 : std::sin(theta);
	PF_FloatMatrix matrix = {{
		{c * sx * rotateScale, -s * scale * rotateScale, 0},
		{s * sx * rotateScale,  c * scale * rotateScale, 0},
		{anchorX, anchorY, 1}
	}};
	for (int i = 0; i < 2; ++i) {
		matrix.mat[2][i] += tr.dx * state * matrix.mat[0][i] + tr.dy * state * matrix.mat[1][i];
		matrix.mat[2][i] -= anchorX * matrix.mat[0][i] + anchorY * matrix.mat[1][i];
	}
	return matrix;
}

static bool HasArea(const PF_Rect& r)
{
	return r.left < r.right && r.top < r.bottom;
}

static PF_Rect ClipRect(const PF_Rect& a, const PF_Rect& b)
{
	PF_Rect r = {(std::max)(a.left, b.left), (std::max)(a.top, b.top),
		(std::min)(a.right, b.right), (std::min)(a.bottom, b.bottom)};
	return HasArea(r) ? r : PF_Rect{};
}

static bool ContainsRect(const PF_Rect& outer, const PF_Rect& inner)
{
	return outer.left <= inner.left && outer.top <= inner.top &&
		outer.right >= inner.right && outer.bottom >= inner.bottom;
}

static bool PixelTranslation(const PF_FloatMatrix& m)
{
	return m.mat[0][0] == 1 && m.mat[1][1] == 1 && m.mat[0][1] == 0 && m.mat[1][0] == 0 &&
		m.mat[2][0] == std::trunc(m.mat[2][0]) && m.mat[2][1] == std::trunc(m.mat[2][1]);
}

static A_long PixelEdge(double value)
{
	// Keep differences of two edges representable in an A_long.
	const double limit = (std::numeric_limits<A_long>::max)() / 2;
	return static_cast<A_long>((std::max)(-limit, (std::min)(limit, value)));
}

// Enclose all four corners. Do not truncate negative/subpixel edges toward zero.
static PF_Rect MapRect(const PF_Rect& r, const PF_FloatMatrix& m, double padding = 0)
{
	if (!HasArea(r)) return {};
	A_long lo[2], hi[2];
	for (int i = 0; i < 2; ++i) {
		const double x1 = r.left * m.mat[0][i], x2 = r.right * m.mat[0][i];
		const double y1 = r.top * m.mat[1][i], y2 = r.bottom * m.mat[1][i];
		lo[i] = PixelEdge(std::floor((std::min)(x1, x2) + (std::min)(y1, y2) + m.mat[2][i] - padding));
		hi[i] = PixelEdge(std::ceil((std::max)(x1, x2) + (std::max)(y1, y2) + m.mat[2][i] + padding));
	}
	return {lo[0], lo[1], hi[0], hi[1]};
}

// Shared by SmartFX requests and the standalone CUDA sampler.
static bool InvertAffine(const PF_FloatMatrix& m, PF_FloatMatrix& inv)
{
	const double det = m.mat[0][0] * m.mat[1][1] - m.mat[0][1] * m.mat[1][0];
	if (!std::isfinite(det) || det == 0 ||
		!std::isfinite(m.mat[2][0]) || !std::isfinite(m.mat[2][1])) return false;
	inv = {{
		{m.mat[1][1] / det, -m.mat[0][1] / det, 0},
		{-m.mat[1][0] / det, m.mat[0][0] / det, 0},
		{0, 0, 1}
	}};
	for (int i = 0; i < 2; ++i) {
		inv.mat[2][i] = -m.mat[2][0] * inv.mat[0][i] - m.mat[2][1] * inv.mat[1][i];
	}
	return true;
}

// Inverse-map the requested tile, allowing two source pixels for interpolation.
static bool SourceRegion(const PF_FloatMatrix& m, const PF_Rect& tile, PF_Rect& region)
{
	PF_FloatMatrix inv{};
	if (!InvertAffine(m, inv)) return false;
	region = MapRect(tile, inv, 2);
	return true;
}
