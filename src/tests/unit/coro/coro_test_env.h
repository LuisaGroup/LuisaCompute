#pragma once

#include <cstdlib>
#include <luisa/core/stl/string.h>

namespace luisa::test::coro_test {

class ScopedEnvVar {
    luisa::string _name;
    bool _had_prev{false};
    luisa::string _prev;

public:
    ScopedEnvVar(const char *name, const char *value) noexcept
        : _name{name} {
        if (const char *old = std::getenv(name); old != nullptr) {
            _had_prev = true;
            _prev = old;
        }
#ifdef _WIN32
        _putenv_s(name, value == nullptr ? "" : value);
#else
        if (value == nullptr) {
            ::unsetenv(name);
        } else {
            ::setenv(name, value, 1);
        }
#endif
    }

    ~ScopedEnvVar() noexcept {
#ifdef _WIN32
        _putenv_s(_name.c_str(), _had_prev ? _prev.c_str() : "");
#else
        if (_had_prev) {
            ::setenv(_name.c_str(), _prev.c_str(), 1);
        } else {
            ::unsetenv(_name.c_str());
        }
#endif
    }
};

}// namespace luisa::test::coro_test
