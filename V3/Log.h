#pragma once

// Initialization tracing for Debug builds. Release builds compile KT_LOG away.
#ifdef KTRIGGER_TRACE_LOG
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#if !defined(_WIN32)
#include <unistd.h>
#endif

static void KTLog(const char* format, ...) {
#if defined(_WIN32)
    char path[1024];
    const char* dir = std::getenv("TEMP");
    if (!dir || !*dir) dir = std::getenv("TMP");
    if (!dir || !*dir) dir = ".";
    std::snprintf(path, sizeof(path), "%s\\KTrigger.log", dir);
#else
    const char* path = "/tmp/KTrigger.log";
#endif
    FILE* file = std::fopen(path, "a");
    if (!file) return;
    va_list args;
    va_start(args, format);
    std::vfprintf(file, format, args);
    va_end(args);
    std::fputc('\n', file);
    std::fclose(file);
}
#define KT_LOG(...) KTLog(__VA_ARGS__)
#if !defined(_WIN32)
// Creating /tmp/KTrigger.ascii switches Debug builds to ASCII-only labels.
static bool KTAsciiMode() { return ::access("/tmp/KTrigger.ascii", F_OK) == 0; }
#endif
#else
#define KT_LOG(...) ((void)0)
#endif
