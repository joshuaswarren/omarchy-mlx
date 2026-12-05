// The ring backend ships activations between ranks over plain TCP sockets
// (mlx/distributed/ring/ring.cpp). On Linux the upstream worker loop has
// three failure modes a high-latency or churn-prone link (Tailscale) hits
// mid-decode: a send on a torn-down connection raises SIGPIPE and kills the
// whole process, a routine EINTR/EAGAIN is counted as a connection error,
// and an empty/full socket spins at 100% CPU instead of waiting for
// readiness. This file pins the socket contracts the patched loop relies on.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <vector>

namespace {

int closed_sender_socket() {
  int fds[2];
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) {
    return -1;
  }
  close(fds[1]);
  return fds[0];
}

} // namespace

// Reproduces the observed mid-decode failure: with the default send flags a
// write on a connection the peer has torn down delivers SIGPIPE, whose
// default disposition terminates the process. The surviving rank then sees
// recv() return 0, exhausts its error budget, and aborts the collective with
// "connection to a peer was lost". The fix sends with MSG_NOSIGNAL.
TEST_CASE("ring: send on a closed peer returns EPIPE, never SIGPIPE") {
  int fd = closed_sender_socket();
  REQUIRE(fd >= 0);

  pid_t child = fork();
  REQUIRE(child >= 0);
  if (child == 0) {
    // Default flags, as upstream calls send(2): repeated writes prime the
    // FIN/RST state, then one raises SIGPIPE.
    char buf[65536] = {};
    for (int i = 0; i < 4096; i++) {
      if (::send(fd, buf, sizeof(buf), 0) < 0) {
        _exit(0);
      }
    }
    _exit(0);
  }
  int status = 0;
  REQUIRE(waitpid(child, &status, 0) == child);
  CHECK(WIFSIGNALED(status));
  if (WIFSIGNALED(status)) {
    CHECK(WTERMSIG(status) == SIGPIPE);
  }
  close(fd);

  fd = closed_sender_socket();
  REQUIRE(fd >= 0);
  char byte = 0;
  ssize_t r = -1;
  // Keep writing until the kernel reports the torn-down connection.
  for (int i = 0; i < (1 << 24) && r >= 0; i++) {
    r = ::send(fd, &byte, 1, MSG_NOSIGNAL);
  }
  CHECK(r == -1);
  CHECK(errno == EPIPE);
  close(fd);
}

// A temporarily empty receive queue or full send queue yields EAGAIN, not an
// error worth counting toward the connection-loss budget.
TEST_CASE("ring: empty nonblocking recv reports EAGAIN") {
  int fds[2];
  REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
  int flags = fcntl(fds[0], F_GETFL, 0);
  REQUIRE(fcntl(fds[0], F_SETFL, flags | O_NONBLOCK) == 0);
  char byte;
  CHECK(::recv(fds[0], &byte, 1, 0) == -1);
  CHECK((errno == EAGAIN || errno == EWOULDBLOCK));
  close(fds[0]);
  close(fds[1]);
}

// The idle path must sleep on the socket, not spin: poll reports a dead peer
// immediately and a quiet-but-live peer not at all.
TEST_CASE("ring: poll wakes on peer teardown and sleeps on a live socket") {
  int fds[2];
  REQUIRE(socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
  int flags = fcntl(fds[0], F_GETFL, 0);
  REQUIRE(fcntl(fds[0], F_SETFL, flags | O_NONBLOCK) == 0);

  struct pollfd live = {fds[0], POLLIN, 0};
  CHECK(::poll(&live, 1, 20) == 0);

  close(fds[1]);
  struct pollfd dead = {fds[0], POLLIN, 0};
  CHECK(::poll(&dead, 1, 1000) == 1);
  CHECK((dead.revents & (POLLIN | POLLHUP | POLLERR)) != 0);
  close(fds[0]);
}
