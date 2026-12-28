// STREAM-style Copy and Triad, double precision. No MLX or GPU dispatch.
#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#ifndef STREAM_ARRAY_SIZE
#define STREAM_ARRAY_SIZE (1u << 26)
#endif

enum { THREADS = 12, BLOCK = 32768, WARMUP = 2, REPS = 10 };
static double *a, *b, *c;
static atomic_size_t next;

// Darwin lacks pthread_barrier_t. Include the coordinator at both ends of
// each timed pass so even the slowest worker's last store is accounted for.
static void barrier(void) {
    static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
    static pthread_cond_t ready = PTHREAD_COND_INITIALIZER;
    static unsigned arrived, generation;
    pthread_mutex_lock(&mutex);
    unsigned current = generation;
    if (++arrived == THREADS + 1) {
        arrived = 0;
        ++generation;
        pthread_cond_broadcast(&ready);
    } else {
        while (current == generation)
            pthread_cond_wait(&ready, &mutex);
    }
    pthread_mutex_unlock(&mutex);
}

static void *worker(void *unused) {
    (void)unused;
    for (int pass = 0; pass < 2 * (WARMUP + REPS); ++pass) {
        barrier();
        // Schedule contiguous blocks dynamically across the core types.
        for (;;) {
            size_t start = atomic_fetch_add_explicit(&next, BLOCK, memory_order_relaxed);
            if (start >= STREAM_ARRAY_SIZE)
                break;
            size_t end = start + BLOCK;
            if (end > STREAM_ARRAY_SIZE)
                end = STREAM_ARRAY_SIZE;
            if (pass % 2 == 0) {
                for (size_t i = start; i < end; ++i)
                    c[i] = a[i];
            } else {
                for (size_t i = start; i < end; ++i)
                    a[i] = b[i] + 3.0 * c[i];
            }
        }
        barrier();
    }
    return NULL;
}

static uint64_t now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) {
        perror("clock_gettime");
        exit(2);
    }
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

int main(void) {
    size_t bytes = STREAM_ARRAY_SIZE * sizeof(double);
    a = malloc(bytes);
    b = malloc(bytes);
    c = malloc(bytes);
    if (!a || !b || !c) {
        perror("STREAM arrays");
        return 2;
    }
    for (size_t i = 0; i < STREAM_ARRAY_SIZE; ++i) {
        a[i] = 1 + i % 251;
        b[i] = 1 + i % 53;
        c[i] = 0;
    }
    pthread_t threads[THREADS];
    for (int i = 0; i < THREADS; ++i) {
        if (pthread_create(&threads[i], NULL, worker, NULL) != 0) {
            fprintf(stderr, "cannot start STREAM worker %d\n", i);
            return 2;
        }
    }
    uint64_t elapsed[2][REPS];
    for (int r = -WARMUP; r < REPS; ++r) {
        for (int op = 0; op < 2; ++op) {
            atomic_store(&next, 0);
            uint64_t start = now_ns();
            barrier();
            barrier();
            uint64_t end = now_ns();
            if (r >= 0)
                elapsed[op][r] = end - start;
        }
    }
    for (int i = 0; i < THREADS; ++i)
        pthread_join(threads[i], NULL);

    // After k pairs c holds a_(k-1). These integers are exact in binary64.
    double power = 1;
    for (int k = 1; k < WARMUP + REPS; ++k)
        power *= 3;
    for (size_t i = 0; i < STREAM_ARRAY_SIZE; ++i) {
        double bi = 1 + i % 53;
        double ci = power * (1 + i % 251) + (power - 1) / 2 * bi;
        if (b[i] != bi || c[i] != ci || a[i] != bi + 3 * ci) {
            fprintf(stderr, "STREAM validation failed at index %zu\n", i);
            return 1;
        }
    }
    printf("{\"validated_elements\":%zu,\"threads\":%d,\"warmups\":%d,\"elapsed_ns\":{",
           (size_t)STREAM_ARRAY_SIZE, THREADS, WARMUP);
    for (int op = 0; op < 2; ++op) {
        printf("%s\"%s\":[", op ? "," : "", op ? "Triad" : "Copy");
        for (int r = 0; r < REPS; ++r)
            printf("%s%" PRIu64, r ? "," : "", elapsed[op][r]);
        printf("]");
    }
    puts("}}");
    free(a);
    free(b);
    free(c);
    return 0;
}
