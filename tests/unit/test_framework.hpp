#pragma once
// Minimal test harness: TEST(name) { CHECK(...); CHECK_NEAR(a, b, tol); }  + EDGEAI_TEST_MAIN()

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace edgeai_test {

struct Case {
    const char* name;
    std::function<void()> fn;
};

inline std::vector<Case>& cases() {
    static std::vector<Case> c;
    return c;
}
inline int& failures() {
    static int f = 0;
    return f;
}
struct Registrar {
    Registrar(const char* n, std::function<void()> f) { cases().push_back({n, std::move(f)}); }
};

inline int runAll() {
    int failed_cases = 0;
    for (auto& c : cases()) {
        const int before = failures();
        c.fn();
        const bool ok = failures() == before;
        failed_cases += ok ? 0 : 1;
        std::printf("[%s] %s\n", ok ? " OK " : "FAIL", c.name);
    }
    std::printf("%zu tests, %d failed\n", cases().size(), failed_cases);
    return failed_cases == 0 ? 0 : 1;
}

}  // namespace edgeai_test

#define EDGEAI_CAT2(a, b) a##b
#define EDGEAI_CAT(a, b) EDGEAI_CAT2(a, b)

#define TEST(name)                                                                       \
    static void name();                                                                  \
    static ::edgeai_test::Registrar EDGEAI_CAT(reg_, name)(#name, name);                 \
    static void name()

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            ++::edgeai_test::failures();                                                 \
            std::printf("  %s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond);        \
        }                                                                                \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                            \
    do {                                                                                 \
        const double _a = (a), _b = (b);                                                 \
        if (!(std::fabs(_a - _b) <= (tol))) {                                            \
            ++::edgeai_test::failures();                                                 \
            std::printf("  %s:%d: |%s - %s| = |%.9g - %.9g| > %g\n", __FILE__, __LINE__, \
                        #a, #b, _a, _b, static_cast<double>(tol));                        \
        }                                                                                \
    } while (0)

#define EDGEAI_TEST_MAIN() \
    int main() { return ::edgeai_test::runAll(); }
