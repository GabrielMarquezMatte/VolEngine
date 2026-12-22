#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace ve::fuzz
{

// The bytes of a fuzzer input read as the choices of a test; once they run out every choice is the first one.
class Input
{
  public:
    Input(const std::uint8_t* data, std::size_t size) : bytes_(data, size)
    {
    }

    std::uint8_t byte()
    {
        if (bytes_.empty())
        {
            return 0;
        }
        const std::uint8_t value = bytes_.front();
        bytes_ = bytes_.subspan(1);
        return value;
    }

    // In [0, count), for 0 < count <= 256.
    int pick(int count)
    {
        return byte() % count;
    }

    // True once in `count` choices, and once the bytes run out.
    bool one_in(int count)
    {
        return pick(count) == 0;
    }

    // In [-8, 8), in steps of 2^-12.
    double bounded()
    {
        const int high = byte();
        const int low = byte();
        return static_cast<double>(high * 256 + low) / 4096.0 - 8.0;
    }

    // Any double: an edge value, raw bits, or a number of ordinary or widely varied size.
    double any()
    {
        switch (pick(4))
        {
            case 0:
                return kEdges[static_cast<std::size_t>(pick(static_cast<int>(kEdges.size())))];
            case 1:
                return raw();
            case 2:
                return bounded() * std::pow(10.0, pick(41) - 20);
            default:
                return bounded();
        }
    }

  private:
    using Limits = std::numeric_limits<double>;
    static constexpr std::array<double, 16> kEdges{0.0,
                                                   -0.0,
                                                   1.0,
                                                   -1.0,
                                                   0.5,
                                                   2.0,
                                                   100.0,
                                                   1e-8,
                                                   1e-300,
                                                   1e300,
                                                   -1e300,
                                                   Limits::denorm_min(),
                                                   Limits::max(),
                                                   Limits::infinity(),
                                                   -Limits::infinity(),
                                                   Limits::quiet_NaN()};

    double raw()
    {
        std::uint64_t bits = 0;
        for (int i = 0; i < 8; ++i)
        {
            bits = bits << 8 | byte();
        }
        return std::bit_cast<double>(bits);
    }

    std::span<const std::uint8_t> bytes_;
};

} // namespace ve::fuzz
