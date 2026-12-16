// tsbind_shim.c — LD_PRELOAD interposer logging every
// DRM_IOCTL_ASAHI_GEM_BIND_OBJECT ioctl with its struct contents.
// request = _IOWR('d', 0x40+7, struct(40B)) = 0xC0286447
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdarg.h>
#include <sys/ioctl.h>
#include <errno.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#define REQ_BIND_OBJECT 0xC0286447UL

struct bind_obj {
    uint32_t op, flags, handle, vm_id;
    uint64_t offset, range;
    uint32_t object_handle, pad;
};

typedef int (*ioctl_fn)(int, unsigned long, ...);
static ioctl_fn real_ioctl;
static FILE *logf;

__attribute__((constructor)) static void init(void) {
    real_ioctl = (ioctl_fn)dlsym(RTLD_NEXT, "ioctl");
    const char *p = getenv("TSBIND_LOG");
    logf = p ? fopen(p, "a") : stderr;
    if (!logf) logf = stderr;
    setvbuf(logf, NULL, _IOLBF, 0);
}

int ioctl(int fd, unsigned long req, ...) {
    va_list ap; va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (!real_ioctl) real_ioctl = (ioctl_fn)dlsym(RTLD_NEXT, "ioctl");
    if (req == REQ_BIND_OBJECT && arg) {
        struct bind_obj *b = arg;
        fprintf(logf, "BIND fd=%d op=%u flags=0x%x handle=%u off=%llu range=%llu\n",
                fd, b->op, b->flags, b->handle,
                (unsigned long long)b->offset, (unsigned long long)b->range);
        int rc = real_ioctl(fd, req, arg);
        int e = errno;
        fprintf(logf, "BIND rc=%d errno=%d(%s) obj_handle=%u\n",
                rc, e, strerror(e), b->object_handle);
        errno = e;
        return rc;
    }
    return real_ioctl(fd, req, arg);
}
