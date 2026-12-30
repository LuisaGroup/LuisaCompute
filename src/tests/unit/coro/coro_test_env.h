#pragma once

#include <cstdlib>
#include <string>

namespace luisa::test::coro_test {

class ScopedEnvVar {
    std::string _name;
    bool _had_prev{false};
    std::string _prev;

public:
    ScopedEnvVar(const char *name, const char *value)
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

    ~ScopedEnvVar() {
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
