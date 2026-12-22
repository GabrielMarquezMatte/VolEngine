#include "dist/cdf.hpp"
#include "dist/moments.hpp"
#include "x87_precision.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <thread>
#include <utility>
#include <vector>

namespace
{

using ve::Dist;

struct CdfCase
{
    Dist dist;
    ve::dist::ShapeParameters<double> parameters;
    std::array<double, 2> expected;
};

constexpr std::array<CdfCase, 8> kCases{{
    {Dist::Norm, {}, {0.066807201268858085, 0.61791142218895256}},
    {Dist::Std, {.shape = 6.0}, {0.057919999999999978, 0.63704250791223438}},
    {Dist::Ged, {.shape = 1.4}, {0.064408960501297186, 0.64087619258778505}},
    {Dist::Sstd, {.skew = 1.3, .shape = 6.0}, {0.039613691296787761, 0.67012366619190511}},
    {Dist::Sged, {.skew = 0.8, .shape = 1.6}, {0.076324648554635791, 0.59341768109990278}},
    {Dist::Nig, {.skew = 0.3, .shape = 1.2}, {0.043694526826888819, 0.67937614224277576}},
    {Dist::Ghyp, {.skew = -0.2, .shape = 2.0, .ghlambda = -1.5}, {0.065568350139092985, 0.61898170922993212}},
    {Dist::Jsu, {.skew = 0.5, .shape = 1.8}, {0.047633763880890301, 0.66242721987116615}},
}};

TEST(Cdf, MatchesRugarch)
{
    constexpr std::array<double, 2> points{-1.5, 0.3};
    for (const CdfCase& sample : kCases)
    {
        for (std::size_t i = 0; i < points.size(); ++i)
        {
            double tolerance = sample.expected[i] * 1e-9;
            if (sample.dist == Dist::Nig || sample.dist == Dist::Ghyp)
            {
                tolerance = 1e-8;
            }
            double actual = ve::dist::cdf(sample.dist, sample.parameters, points[i]);
            EXPECT_NEAR(actual, sample.expected[i], tolerance);
        }
    }
}

void check_derivative(Dist dist, const ve::dist::ShapeParameters<double>& parameters)
{
    auto density = ve::dist::make_density(dist, parameters);
    constexpr double h = 1e-4;
    for (double z : {-2.0, -0.3, 0.7, 2.5})
    {
        double upper = ve::dist::cdf(dist, parameters, z + h);
        double lower = ve::dist::cdf(dist, parameters, z - h);
        double derivative = (upper - lower) / (2 * h);
        double expected = std::exp(ve::dist::log_density(density, z));
        EXPECT_NEAR(derivative, expected, expected * 1e-6) << static_cast<int>(dist) << " " << z;
    }
    double below_zero = ve::dist::probability_below_zero(dist, parameters);
    EXPECT_NEAR(ve::dist::cdf(dist, parameters, 0.0), below_zero, 1e-10);
}

TEST(Cdf, DerivativeIsTheDensity)
{
    for (const CdfCase& sample : kCases)
    {
        check_derivative(sample.dist, sample.parameters);
        auto parameters = sample.parameters;
        parameters.shape += 0.8;
        if (ve::dist::is_fernandez_steel(sample.dist))
        {
            parameters.skew = 1.0 / parameters.skew;
        }
        check_derivative(sample.dist, parameters);
    }
}

TEST(Cdf, SortedMatchesPointwise)
{
    std::vector<double> points;
    for (std::size_t i = 0; i < 200; ++i)
    {
        points.push_back(-6.0 + 12.0 * static_cast<double>(i) / 199.0);
    }
    for (const CdfCase& sample : kCases)
    {
        auto values = ve::dist::sorted_cdf(sample.dist, sample.parameters, points);
        for (std::size_t i = 0; i < points.size(); ++i)
        {
            EXPECT_NEAR(values[i], ve::dist::cdf(sample.dist, sample.parameters, points[i]), 1e-10);
        }
        EXPECT_TRUE(ve::dist::sorted_cdf(sample.dist, sample.parameters, {}).empty());
    }
}

void check_tails(Dist dist, const ve::dist::ShapeParameters<double>& parameters)
{
    double previous = 0.0;
    for (double z : {-40.0, -8.0, 0.0, 8.0, 40.0})
    {
        double value = ve::dist::cdf(dist, parameters, z);
        EXPECT_TRUE(std::isfinite(value));
        EXPECT_GE(value, previous);
        EXPECT_LE(value, 1.0);
        previous = value;
    }
}

TEST(Cdf, TailsStayInRange)
{
    for (const CdfCase& sample : kCases)
    {
        check_tails(sample.dist, sample.parameters);
        double infinity = std::numeric_limits<double>::infinity();
        EXPECT_EQ(ve::dist::cdf(sample.dist, sample.parameters, -infinity), 0.0);
        EXPECT_EQ(ve::dist::cdf(sample.dist, sample.parameters, infinity), 1.0);
    }
    check_tails(Dist::Std, {.shape = 2.05});
    check_tails(Dist::Ghyp, {.skew = -0.2, .shape = 0.3, .ghlambda = -1.5});
}

// The pointwise nig and ghyp cdf switches from the tail integral to the integral from 0 at |z| = 1: it stays monotone
// across both switches to rounding, even for a peaked density (zeta 0.01); the switch used to jump by 8.6e-9.
TEST(Cdf, ContinuousAcrossTheTailSwitch)
{
    for (ve::dist::ShapeParameters<double> parameters :
         {ve::dist::ShapeParameters<double>{.skew = 0.9, .shape = 0.01}, ve::dist::ShapeParameters<double>{.skew = -0.5, .shape = 0.05},
          ve::dist::ShapeParameters<double>{.skew = 0.3, .shape = 1.2}})
    {
        for (double edge : {-1.0, 1.0})
        {
            double below = ve::dist::cdf(Dist::Nig, parameters, std::nextafter(edge, -2.0));
            double at = ve::dist::cdf(Dist::Nig, parameters, edge);
            double above = ve::dist::cdf(Dist::Nig, parameters, std::nextafter(edge, 2.0));
            EXPECT_LE(below, at + 1e-14) << parameters.skew << " " << edge;
            EXPECT_LE(at, above + 1e-14) << parameters.skew << " " << edge;
            EXPECT_NEAR(below, above, 1e-12) << parameters.skew << " " << edge;
        }
    }
}

// Near its variance-gamma limit a skewed ghyp starts at a steep edge at its location, here at z = -1.2186: no rule may
// step over it, below the switch to the tail integral or above it. The expected values are the density integrated over
// z - location in 30-point Gauss pieces of at most 1/8; the mirrored skew gives 1 minus them.
TEST(Cdf, EdgeBeyondTheTailSwitch)
{
    const ve::dist::ShapeParameters<double> right{.skew = 0.99, .shape = 1e-3, .ghlambda = 1.5};
    const ve::dist::ShapeParameters<double> left{.skew = -0.99, .shape = 1e-3, .ghlambda = 1.5};
    for (const auto& [z, expected] :
         {std::pair{-1.2, 0.0039470001020993}, std::pair{-1.05, 0.0656116213523290}, std::pair{0.0, 0.6083709342491878},
          std::pair{1.05, 0.8656029247951572}, std::pair{1.2, 0.8854036109474890}})
    {
        EXPECT_NEAR(ve::dist::cdf(Dist::Ghyp, right, z), expected, 1e-10) << z;
        EXPECT_NEAR(ve::dist::cdf(Dist::Ghyp, left, -z), 1.0 - expected, 1e-10) << z;
    }
    EXPECT_NEAR(ve::dist::QuantileTable(Dist::Ghyp, right)(0.0656116213523290), -1.05, 1e-9);
}

// Where the density underflows right past -1 (or 1) no mass is left beyond it.
TEST(Cdf, NoMassBeyondAnUnderflow)
{
    EXPECT_EQ(ve::dist::cdf(Dist::Ghyp, {.skew = 0.9995, .shape = 0.01, .ghlambda = 0.0}, -1.5), 0.0);
    EXPECT_EQ(ve::dist::cdf(Dist::Ghyp, {.skew = -0.9995, .shape = 0.01, .ghlambda = 0.0}, 1.5), 1.0);
}

// sorted_cdf on the sample size of a fit, with the narrow gaps of 5000 points: the same values as pointwise.
TEST(Cdf, SortedMatchesPointwiseOnDenseSamples)
{
    std::vector<double> points;
    for (std::size_t i = 0; i < 5000; ++i)
    {
        double u = (static_cast<double>(i) + 0.5) / 5000.0;
        points.push_back(4.0 * std::tan(3.0 * (u - 0.5)) / std::tan(1.5));
    }
    for (ve::dist::ShapeParameters<double> parameters :
         {ve::dist::ShapeParameters<double>{.skew = -0.2, .shape = 2.0, .ghlambda = -1.5},
          ve::dist::ShapeParameters<double>{.skew = 0.6, .shape = 0.05, .ghlambda = 1.0}})
    {
        auto values = ve::dist::sorted_cdf(Dist::Ghyp, parameters, points);
        for (std::size_t i = 0; i < points.size(); i += 97)
        {
            EXPECT_NEAR(values[i], ve::dist::cdf(Dist::Ghyp, parameters, points[i]), 1e-10) << points[i];
        }
    }
}


std::vector<CdfCase> quantile_cases()
{
    std::vector<CdfCase> cases(kCases.begin(), kCases.end());
    cases.push_back({Dist::Std, {.shape = 8.0}, {}});
    cases.push_back({Dist::Ged, {.shape = 0.6}, {}});
    cases.push_back({Dist::Ged, {.shape = 200.0}, {}});
    cases.push_back({Dist::Sstd, {.skew = 1.4, .shape = 8.0}, {}});
    cases.push_back({Dist::Sged, {.skew = 0.7, .shape = 1.5}, {}});
    cases.push_back({Dist::Nig, {.skew = -0.4, .shape = 1.5}, {}});
    cases.push_back({Dist::Ghyp, {.skew = 0.3, .shape = 2.0, .ghlambda = -1.5}, {}});
    cases.push_back({Dist::Ghyp, {.skew = 0.3, .shape = 2.0, .ghlambda = 2.0}, {}});
    cases.push_back({Dist::Jsu, {.skew = 0.8, .shape = 1.5}, {}});
    return cases;
}

// The cdf of a ged at a large shape: 0.5 (|z| / scale)^nu underflows to 0 well inside the support, which turned the
// cdf there into the cdf of the centre. It must equal the integral of the density between two points inside.
TEST(Cdf, GedLargeShapeMatchesTheDensityIntegral)
{
    for (double shape : {200.0, 500.0, 1000.0})
    {
        const ve::dist::ShapeParameters<double> parameters{.shape = shape};
        const ve::dist::Density<double> density = ve::dist::make_density(Dist::Ged, parameters);
        const std::array<double, 5> points{-1.2, -0.5, 0.0, 0.3, 1.0};
        for (std::size_t i = 1; i < points.size(); ++i)
        {
            constexpr int kSteps = 200000;
            const double width = (points[i] - points[i - 1]) / kSteps;
            double integral = 0.0;
            for (int k = 0; k < kSteps; ++k)
            {
                integral += width * std::exp(ve::dist::log_density(density, points[i - 1] + (k + 0.5) * width));
            }
            EXPECT_NEAR(ve::dist::cdf(Dist::Ged, parameters, points[i]) - ve::dist::cdf(Dist::Ged, parameters, points[i - 1]),
                        integral, 1e-9)
                << "shape " << shape << " from " << points[i - 1] << " to " << points[i];
        }
    }
}

constexpr std::array<double, 9> kProbabilities{1e-12, 1e-6, 0.01, 0.3, 0.5, 0.7, 0.99, 1.0 - 1e-6, 1.0 - 1e-12};

TEST(DistQuantile, InvertsTheCdf)
{
    for (const CdfCase& sample : quantile_cases())
    {
        for (double u : kProbabilities)
        {
            double z = ve::dist::quantile(sample.dist, sample.parameters, u);
            double back = ve::dist::cdf(sample.dist, sample.parameters, z);
            EXPECT_NEAR(back, u, 1e-12 * std::min(u, 1.0 - u) + 1e-15)
                << static_cast<int>(sample.dist) << " shape " << sample.parameters.shape << " u " << u;
        }
    }
}

TEST(DistQuantile, KnownValues)
{
    EXPECT_NEAR(ve::dist::quantile(Dist::Norm, {}, 0.975), 1.959963984540054, 1e-14);
    // t_5^-1(0.975) = 2.570581835636314, standardized by sqrt(3 / 5).
    EXPECT_NEAR(ve::dist::quantile(Dist::Std, {.shape = 5.0}, 0.975), 2.570581835636314 * std::sqrt(3.0 / 5.0), 1e-14);
    for (const CdfCase& sample : {CdfCase{Dist::Norm, {}, {}}, CdfCase{Dist::Std, {.shape = 6.0}, {}},
                                  CdfCase{Dist::Ged, {.shape = 1.4}, {}},
                                  CdfCase{Dist::Nig, {.skew = 0.0, .shape = 1.2}, {}},
                                  CdfCase{Dist::Ghyp, {.skew = 0.0, .shape = 2.0, .ghlambda = -1.5}, {}},
                                  CdfCase{Dist::Jsu, {.skew = 0.0, .shape = 1.8}, {}}})
    {
        EXPECT_NEAR(ve::dist::quantile(sample.dist, sample.parameters, 0.5), 0.0, 1e-12) << static_cast<int>(sample.dist);
    }
    EXPECT_EQ(ve::dist::quantile(Dist::Norm, {}, 0.5), 0.0);
    EXPECT_EQ(ve::dist::quantile(Dist::Std, {.shape = 6.0}, 0.5), 0.0);
    EXPECT_EQ(ve::dist::quantile(Dist::Ged, {.shape = 1.4}, 0.5), 0.0);
}

TEST(DistQuantile, Monotone)
{
    for (const CdfCase& sample : quantile_cases())
    {
        double previous = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 1; i <= 1000; ++i)
        {
            double u = static_cast<double>(i) / 1001.0;
            double z = ve::dist::quantile(sample.dist, sample.parameters, u);
            EXPECT_GT(z, previous) << static_cast<int>(sample.dist) << " shape " << sample.parameters.shape << " u " << u;
            previous = z;
        }
    }
}

TEST(DistQuantile, OutsideTheDomain)
{
    EXPECT_TRUE(std::isnan(ve::dist::quantile(Dist::Std, {.shape = 2.0}, 0.3)));
    EXPECT_TRUE(std::isnan(ve::dist::quantile(Dist::Norm, {}, -0.1)));
    EXPECT_TRUE(std::isnan(ve::dist::quantile(Dist::Norm, {}, std::numeric_limits<double>::quiet_NaN())));
    EXPECT_EQ(ve::dist::quantile(Dist::Norm, {}, 0.0), -std::numeric_limits<double>::infinity());
    EXPECT_EQ(ve::dist::quantile(Dist::Norm, {}, 1.0), std::numeric_limits<double>::infinity());
}

TEST(DistQuantile, SameBitsOnAnyThread)
{
    const std::array<std::pair<Dist, ve::dist::ShapeParameters<double>>, 4> cases{
        {{Dist::Std, {.shape = 5.311179277998689}},
         {Dist::Sged, {.skew = 0.8, .shape = 1.6}},
         {Dist::Nig, {.skew = -0.4, .shape = 1.5}},
         {Dist::Ghyp, {.skew = 0.3, .shape = 2.0, .ghlambda = -1.5}}}};
    for (const auto& [dist, parameters] : cases)
    {
        std::vector<double> main_thread;
        std::vector<double> other;
        for (double u : kProbabilities)
        {
            main_thread.push_back(ve::dist::quantile(dist, parameters, u));
        }
        std::thread worker([&] {
            for (double u : kProbabilities)
            {
                other.push_back(ve::dist::quantile(dist, parameters, u));
            }
        });
        worker.join();
        EXPECT_EQ(main_thread, other) << static_cast<int>(dist);
    }
}

// The table of the nig and ghyp quantile (plan 5c-2): same answers as the root solve of `quantile`.
struct HyperbolicCase
{
    Dist dist;
    ve::dist::ShapeParameters<double> parameters;
};

const std::array<HyperbolicCase, 5> kHyperbolicCases{{
    {Dist::Nig, {.skew = -0.4, .shape = 1.5}},
    {Dist::Nig, {.skew = 0.3, .shape = 1.2}},
    {Dist::Ghyp, {.skew = 0.3, .shape = 2.0, .ghlambda = -1.5}},
    {Dist::Ghyp, {.skew = 0.3, .shape = 2.0, .ghlambda = 2.0}},
    {Dist::Ghyp, {.skew = -0.2, .shape = 0.3, .ghlambda = -1.5}},
}};

// How far two roots of the cdf can be told apart: 1e-13 relative, plus what a rounding of 1e-15 in the cdf moves the
// root, which is a lot in the upper tail, where u = 1 - 1e-12 has only four digits left.
double root_tolerance(const HyperbolicCase& sample, double z)
{
    const ve::dist::Density<double> density = ve::dist::make_density(sample.dist, sample.parameters);
    const double pdf = std::exp(ve::dist::log_density(density, z));
    return 1e-13 * std::max(1.0, std::fabs(z)) + 1e-15 / pdf;
}

std::vector<double> table_probabilities()
{
    std::vector<double> probabilities(kProbabilities.begin(), kProbabilities.end());
    for (int i = 0; i <= 2000; ++i)
    {
        probabilities.push_back(1e-4 + (1.0 - 2e-4) * i / 2000.0);
    }
    return probabilities;
}

TEST(QuantileTable, MatchesSolvedQuantile)
{
    for (const HyperbolicCase& sample : kHyperbolicCases)
    {
        const ve::dist::QuantileTable table(sample.dist, sample.parameters);
        for (double u : table_probabilities())
        {
            const double expected = ve::dist::quantile(sample.dist, sample.parameters, u);
            const double actual = table(u);
            EXPECT_NEAR(actual, expected, root_tolerance(sample, expected))
                << static_cast<int>(sample.dist) << " shape " << sample.parameters.shape << " u " << u;
            EXPECT_NEAR(ve::dist::cdf(sample.dist, sample.parameters, actual), u, 1e-13)
                << static_cast<int>(sample.dist) << " shape " << sample.parameters.shape << " u " << u;
        }
    }
}

TEST(QuantileTable, OtherDistributionsDelegate)
{
    for (const CdfCase& sample : quantile_cases())
    {
        if (sample.dist == Dist::Nig || sample.dist == Dist::Ghyp)
        {
            continue;
        }
        const ve::dist::QuantileTable table(sample.dist, sample.parameters);
        for (double u : kProbabilities)
        {
            EXPECT_EQ(table(u), ve::dist::quantile(sample.dist, sample.parameters, u))
                << static_cast<int>(sample.dist) << " u " << u;
        }
    }
}

TEST(QuantileTable, EdgesLikeQuantile)
{
    constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<double> edges{0.0, 1.0, kNan, -0.1, 1.1, 1e-12, 1.0 - 1e-12, 1e-300};
    for (const HyperbolicCase& sample : kHyperbolicCases)
    {
        const ve::dist::QuantileTable table(sample.dist, sample.parameters);
        for (double u : edges)
        {
            const double expected = ve::dist::quantile(sample.dist, sample.parameters, u);
            const double actual = table(u);
            if (std::isnan(expected))
            {
                EXPECT_TRUE(std::isnan(actual)) << static_cast<int>(sample.dist) << " u " << u;
                continue;
            }
            if (std::isinf(expected))
            {
                EXPECT_EQ(actual, expected) << static_cast<int>(sample.dist) << " u " << u;
                continue;
            }
            EXPECT_NEAR(actual, expected, root_tolerance(sample, expected))
                << static_cast<int>(sample.dist) << " u " << u;
        }
    }
    // Outside the domain the table answers as quantile does: NaN.
    const ve::dist::QuantileTable invalid(Dist::Nig, {.skew = 1.5, .shape = 1.2});
    EXPECT_TRUE(std::isnan(invalid(0.3)));
    EXPECT_TRUE(std::isnan(invalid(0.0)));
}

// A u that is exactly a node of the table, however the table places them: the cdf of the quantile of a quantile.
TEST(QuantileTable, AtItsOwnNodes)
{
    for (const HyperbolicCase& sample : kHyperbolicCases)
    {
        const ve::dist::QuantileTable table(sample.dist, sample.parameters);
        for (double z : {-5.0, -1.0, -0.3, 0.0, 0.25, 1.0, 3.0})
        {
            const double u = ve::dist::cdf(sample.dist, sample.parameters, z);
            const double expected = ve::dist::quantile(sample.dist, sample.parameters, u);
            EXPECT_NEAR(table(u), expected, root_tolerance(sample, expected))
                << static_cast<int>(sample.dist) << " z " << z;
        }
    }
}

TEST(QuantileTable, Monotone)
{
    for (const HyperbolicCase& sample : kHyperbolicCases)
    {
        const ve::dist::QuantileTable table(sample.dist, sample.parameters);
        double previous = -std::numeric_limits<double>::infinity();
        for (int i = 1; i <= 2000; ++i)
        {
            const double u = static_cast<double>(i) / 2001.0;
            const double z = table(u);
            EXPECT_GT(z, previous) << static_cast<int>(sample.dist) << " u " << u;
            previous = z;
        }
    }
}

TEST(QuantileTable, SameBitsOnAnyThread)
{
    for (const HyperbolicCase& sample : kHyperbolicCases)
    {
        const std::vector<double> probabilities = table_probabilities();
        std::vector<double> built_here;
        std::vector<double> built_there;
        const ve::dist::QuantileTable table(sample.dist, sample.parameters);
        for (double u : probabilities)
        {
            built_here.push_back(table(u));
        }
        std::thread worker([&] {
            const ve::dist::QuantileTable other(sample.dist, sample.parameters);
            for (double u : probabilities)
            {
                built_there.push_back(other(u));
            }
        });
        worker.join();
        EXPECT_EQ(built_here, built_there) << static_cast<int>(sample.dist);
    }
}

// Near 0 the std cdf is 1/2 + f(0) z (1 + O(z^2)), which a cdf rounded through scale / (scale + z^2) ~ 1 loses.
TEST(Cdf, StdKeepsItsDigitsNearTheCenter)
{
    for (double nu : {2.5, 5.0, 30.0})
    {
        ve::dist::LogDensity<double> density = ve::dist::student_log_density(nu);
        double peak = std::exp(ve::dist::log_density(density, 0.0));
        for (double z : {1e-12, 1e-8, -1e-8, 1e-6, -1e-6})
        {
            double cdf = ve::dist::cdf(Dist::Std, {.shape = nu}, z);
            EXPECT_NEAR(cdf - 0.5, peak * z, 2.5e-16) << "nu " << nu << ", z " << z;
        }
    }
}

// For a large nu the t cdf is Phi(t) - phi(t) (t^3 + t) / (4 nu) + O(1 / nu^2), at t = z sqrt(nu / (nu - 2)).
TEST(Cdf, StdLargeShapeMatchesTheNormalExpansion)
{
    for (double nu : {1e8, 1e10, 1e12})
    {
        for (double z : {0.1, 0.5, 2.0, -3.0})
        {
            double t = z * std::sqrt(nu / (nu - 2.0));
            double normal_density = std::exp(-0.5 * t * t) / std::sqrt(2.0 * std::numbers::pi);
            double expected = 0.5 * std::erfc(-t / std::numbers::sqrt2) - normal_density * (t * t * t + t) / (4.0 * nu);
            EXPECT_NEAR(ve::dist::cdf(Dist::Std, {.shape = nu}, z), expected, 1e-15) << "nu " << nu << ", z " << z;
        }
    }
}
}

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
namespace
{

// The x87 precision-control field: a thread whose CRT sets 53-bit precision (the Python main thread on MinGW) and
// one with 64-bit precision (a pool thread) compute long double differently.
unsigned short x87_control()
{
    unsigned short word = 0;
    __asm__ volatile("fnstcw %0" : "=m"(word));
    return word;
}

void set_x87_control(unsigned short word)
{
    __asm__ volatile("fldcw %0" : : "m"(word));
}

}

TEST(DistQuantile, HyperbolicSameBitsAtAnyX87Precision)
{
    const std::array<std::pair<Dist, ve::dist::ShapeParameters<double>>, 2> cases{
        {{Dist::Nig, {.skew = -0.4, .shape = 1.5}}, {Dist::Ghyp, {.skew = 0.3, .shape = 2.0, .ghlambda = -1.5}}}};
    for (const auto& [dist, parameters] : cases)
    {
        const auto values = [&, dist = dist, parameters = parameters] {
            std::vector<double> out;
            for (double u : {1e-4, 0.01, 0.3, 0.5, 0.9, 0.999})
            {
                out.push_back(ve::dist::quantile(dist, parameters, u));
                out.push_back(ve::dist::cdf(dist, parameters, out.back()));
            }
            return out;
        };
        const auto [extended, rounded] = ve::testing::at_both_x87_precisions(values);
        EXPECT_EQ(extended, rounded) << static_cast<int>(dist);
    }
}

TEST(Cdf, SameBitsAtAnyX87Precision)
{
    const unsigned short saved = x87_control();
    const std::array<double, 5> points{-4.3, -1.1, 0.37, 2.2, 6.5};
    std::vector<double> extended;
    std::vector<double> rounded;
    for (const Dist dist : {Dist::Std, Dist::Ged})
    {
        ve::dist::ShapeParameters<double> shape;
        shape.shape = dist == Dist::Std ? 5.311179277998689 : 1.37;
        set_x87_control(static_cast<unsigned short>((saved & ~0x0300U) | 0x0300U));
        for (const double z : points)
        {
            extended.push_back(ve::dist::cdf(dist, shape, z));
        }
        set_x87_control(static_cast<unsigned short>((saved & ~0x0300U) | 0x0200U));
        for (const double z : points)
        {
            rounded.push_back(ve::dist::cdf(dist, shape, z));
        }
        set_x87_control(saved);
    }
    for (std::size_t i = 0; i < extended.size(); ++i)
    {
        EXPECT_EQ(extended[i], rounded[i]) << i;
    }
}
#endif
