/* POSIX TCP key-value coordinator and PJRT multi-host C callbacks.
 *
 * Implements blocking Get, non-blocking TryGet, and Put over length-prefixed
 * TCP frames with zero external dependencies. XLA GPU PJRT invokes the C
 * callbacks from internal C++ worker threads, so all synchronization stays
 * inside pthread primitives without touching the Blood runtime.
 */
#define _POSIX_C_SOURCE 200809L

#include <arpa/inet.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

/* Wire ops and response status codes. */
enum {
  KV_OP_PUT = 1,
  KV_OP_GET = 2,
  KV_OP_TRY_GET = 3,
  KV_OP_DEL = 4,
};

enum {
  KV_STATUS_OK = 0,
  KV_STATUS_NOT_FOUND = 1,
  KV_STATUS_TIMEOUT = 2,
  KV_STATUS_ERROR = 3,
};

/* Cap single payload at 64 MiB to reject malformed frames safely. */
static const uint32_t KV_MAX_BYTES = 64u * 1024u * 1024u;

/* OpenXLA PJRT C API callback ABI (pjrt_c_api.h). */
typedef enum {
  HEMAX_PJRT_ERR_OK = 0,
  HEMAX_PJRT_ERR_DEADLINE_EXCEEDED = 4,
  HEMAX_PJRT_ERR_NOT_FOUND = 5,
  HEMAX_PJRT_ERR_INTERNAL = 13,
  HEMAX_PJRT_ERR_UNAVAILABLE = 14,
} HemaxPjrtErrorCode;

typedef void* (*HemaxPjrtCallbackError)(HemaxPjrtErrorCode code,
                                        const char* message,
                                        size_t message_size);
typedef void (*HemaxPjrtValueDeleter)(char* value);

typedef struct {
  size_t struct_size;
  void* extension_start;
  const char* key;
  size_t key_size;
  int timeout_in_ms;
  HemaxPjrtCallbackError* callback_error;
  void* user_arg;
  char* value;
  size_t value_size;
  HemaxPjrtValueDeleter value_deleter_callback;
} HemaxPjrtKvGetArgs;

typedef struct {
  size_t struct_size;
  void* extension_start;
  const char* key;
  size_t key_size;
  HemaxPjrtCallbackError* callback_error;
  void* user_arg;
  char* value;
  size_t value_size;
  HemaxPjrtValueDeleter value_deleter_callback;
} HemaxPjrtKvTryGetArgs;

typedef struct {
  size_t struct_size;
  void* extension_start;
  const char* key;
  size_t key_size;
  const char* value;
  size_t value_size;
  HemaxPjrtCallbackError* callback_error;
  void* user_arg;
} HemaxPjrtKvPutArgs;

static void write_be32(uint8_t* dst, uint32_t v) {
  dst[0] = (uint8_t)((v >> 24) & 0xffu);
  dst[1] = (uint8_t)((v >> 16) & 0xffu);
  dst[2] = (uint8_t)((v >> 8) & 0xffu);
  dst[3] = (uint8_t)(v & 0xffu);
}

static uint32_t read_be32(const uint8_t* src) {
  return ((uint32_t)src[0] << 24) | ((uint32_t)src[1] << 16) |
         ((uint32_t)src[2] << 8) | (uint32_t)src[3];
}

static int send_all(int fd, const void* buf, size_t len) {
  const uint8_t* p = (const uint8_t*)buf;
  while (len > 0) {
    ssize_t n = send(fd, p, len, MSG_NOSIGNAL);
    if (n < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (n == 0) return -1;
    p += (size_t)n;
    len -= (size_t)n;
  }
  return 0;
}

static int recv_all(int fd, void* buf, size_t len) {
  uint8_t* p = (uint8_t*)buf;
  while (len > 0) {
    ssize_t n = recv(fd, p, len, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (n == 0) return -1;
    p += (size_t)n;
    len -= (size_t)n;
  }
  return 0;
}

static void set_socket_timeout(int fd, int timeout_ms) {
  struct timeval tv;
  if (timeout_ms <= 0) timeout_ms = 30000;
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  int one = 1;
  (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

static struct timespec monotonic_deadline_ms(int64_t timeout_ms) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  if (timeout_ms < 0) timeout_ms = 0;
  ts.tv_sec += (time_t)(timeout_ms / 1000);
  ts.tv_nsec += (long)((timeout_ms % 1000) * 1000000L);
  if (ts.tv_nsec >= 1000000000L) {
    ts.tv_sec += 1;
    ts.tv_nsec -= 1000000000L;
  }
  return ts;
}

/* -------------------- Coordinator Server -------------------- */

typedef struct KvEntry {
  uint8_t* key;
  size_t key_len;
  uint8_t* val;
  size_t val_len;
  struct KvEntry* next;
} KvEntry;

typedef struct KvServer {
  int listen_fd;
  uint16_t port;
  int stopping;
  int active_handlers;
  pthread_mutex_t mu;
  pthread_cond_t cv;
  pthread_t accept_thread;
  KvEntry* head;
} KvServer;

typedef struct {
  KvServer* srv;
  int client_fd;
} KvConnArg;

static KvEntry* kv_find_locked(KvServer* srv, const uint8_t* key, size_t key_len) {
  for (KvEntry* e = srv->head; e != NULL; e = e->next) {
    if (e->key_len == key_len && (key_len == 0 || memcmp(e->key, key, key_len) == 0)) {
      return e;
    }
  }
  return NULL;
}

static int kv_put_locked(KvServer* srv, const uint8_t* key, size_t key_len,
                         const uint8_t* val, size_t val_len) {
  KvEntry* e = kv_find_locked(srv, key, key_len);
  uint8_t* new_val = NULL;
  if (val_len > 0) {
    new_val = (uint8_t*)malloc(val_len);
    if (!new_val) return -1;
    memcpy(new_val, val, val_len);
  }
  if (e) {
    free(e->val);
    e->val = new_val;
    e->val_len = val_len;
    return 0;
  }
  e = (KvEntry*)calloc(1, sizeof(KvEntry));
  if (!e) {
    free(new_val);
    return -1;
  }
  if (key_len > 0) {
    e->key = (uint8_t*)malloc(key_len);
    if (!e->key) {
      free(new_val);
      free(e);
      return -1;
    }
    memcpy(e->key, key, key_len);
  }
  e->key_len = key_len;
  e->val = new_val;
  e->val_len = val_len;
  e->next = srv->head;
  srv->head = e;
  return 0;
}

static void kv_del_locked(KvServer* srv, const uint8_t* key, size_t key_len) {
  KvEntry** link = &srv->head;
  while (*link != NULL) {
    KvEntry* e = *link;
    if (e->key_len == key_len && (key_len == 0 || memcmp(e->key, key, key_len) == 0)) {
      *link = e->next;
      free(e->key);
      free(e->val);
      free(e);
      return;
    }
    link = &e->next;
  }
}

static void kv_send_reply(int fd, uint8_t status, const uint8_t* val, uint32_t val_len) {
  uint8_t hdr[5];
  hdr[0] = status;
  write_be32(hdr + 1, val_len);
  if (send_all(fd, hdr, sizeof(hdr)) == 0 && val_len > 0 && val != NULL) {
    (void)send_all(fd, val, val_len);
  }
}

static void* kv_handle_connection(void* arg) {
  KvConnArg* ca = (KvConnArg*)arg;
  KvServer* srv = ca->srv;
  int fd = ca->client_fd;
  free(ca);

  set_socket_timeout(fd, 60000);
  uint8_t hdr[13];
  if (recv_all(fd, hdr, sizeof(hdr)) != 0) {
    goto done;
  }
  uint8_t op = hdr[0];
  uint32_t timeout_ms = read_be32(hdr + 1);
  uint32_t key_len = read_be32(hdr + 5);
  uint32_t val_len = read_be32(hdr + 9);
  if (key_len > KV_MAX_BYTES || val_len > KV_MAX_BYTES) {
    kv_send_reply(fd, KV_STATUS_ERROR, NULL, 0);
    goto done;
  }

  uint8_t* key = key_len ? (uint8_t*)malloc(key_len) : NULL;
  uint8_t* val = val_len ? (uint8_t*)malloc(val_len) : NULL;
  if ((key_len && !key) || (val_len && !val)) {
    free(key);
    free(val);
    kv_send_reply(fd, KV_STATUS_ERROR, NULL, 0);
    goto done;
  }
  if ((key_len && recv_all(fd, key, key_len) != 0) ||
      (val_len && recv_all(fd, val, val_len) != 0)) {
    free(key);
    free(val);
    goto done;
  }

  if (op == KV_OP_PUT) {
    pthread_mutex_lock(&srv->mu);
    int rc = kv_put_locked(srv, key, key_len, val, val_len);
    if (rc == 0) pthread_cond_broadcast(&srv->cv);
    pthread_mutex_unlock(&srv->mu);
    kv_send_reply(fd, rc == 0 ? KV_STATUS_OK : KV_STATUS_ERROR, NULL, 0);
  } else if (op == KV_OP_TRY_GET) {
    uint8_t* copy = NULL;
    uint32_t copy_len = 0;
    uint8_t status = KV_STATUS_NOT_FOUND;
    pthread_mutex_lock(&srv->mu);
    KvEntry* e = kv_find_locked(srv, key, key_len);
    if (e) {
      copy_len = (uint32_t)e->val_len;
      if (copy_len > 0) {
        copy = (uint8_t*)malloc(copy_len);
        if (copy) memcpy(copy, e->val, copy_len);
      }
      status = (copy_len == 0 || copy != NULL) ? KV_STATUS_OK : KV_STATUS_ERROR;
    }
    pthread_mutex_unlock(&srv->mu);
    kv_send_reply(fd, status, copy, status == KV_STATUS_OK ? copy_len : 0);
    free(copy);
  } else if (op == KV_OP_GET) {
    int64_t wait_ms = (timeout_ms == 0) ? 300000LL : (int64_t)timeout_ms;
    struct timespec deadline = monotonic_deadline_ms(wait_ms);
    uint8_t* copy = NULL;
    uint32_t copy_len = 0;
    uint8_t status = KV_STATUS_TIMEOUT;
    pthread_mutex_lock(&srv->mu);
    for (;;) {
      KvEntry* e = kv_find_locked(srv, key, key_len);
      if (e) {
        copy_len = (uint32_t)e->val_len;
        if (copy_len > 0) {
          copy = (uint8_t*)malloc(copy_len);
          if (copy) memcpy(copy, e->val, copy_len);
        }
        status = (copy_len == 0 || copy != NULL) ? KV_STATUS_OK : KV_STATUS_ERROR;
        break;
      }
      if (srv->stopping) {
        status = KV_STATUS_ERROR;
        break;
      }
      int wrc = pthread_cond_timedwait(&srv->cv, &srv->mu, &deadline);
      if (wrc == ETIMEDOUT) {
        status = KV_STATUS_TIMEOUT;
        break;
      }
    }
    pthread_mutex_unlock(&srv->mu);
    kv_send_reply(fd, status, copy, status == KV_STATUS_OK ? copy_len : 0);
    free(copy);
  } else if (op == KV_OP_DEL) {
    pthread_mutex_lock(&srv->mu);
    kv_del_locked(srv, key, key_len);
    pthread_mutex_unlock(&srv->mu);
    kv_send_reply(fd, KV_STATUS_OK, NULL, 0);
  } else {
    kv_send_reply(fd, KV_STATUS_ERROR, NULL, 0);
  }

  free(key);
  free(val);

done:
  close(fd);
  pthread_mutex_lock(&srv->mu);
  srv->active_handlers -= 1;
  if (srv->active_handlers == 0 && srv->stopping) {
    pthread_cond_broadcast(&srv->cv);
  }
  pthread_mutex_unlock(&srv->mu);
  return NULL;
}

static void* kv_accept_loop(void* arg) {
  KvServer* srv = (KvServer*)arg;
  for (;;) {
    int cfd = accept(srv->listen_fd, NULL, NULL);
    if (cfd < 0) {
      if (errno == EINTR) continue;
      pthread_mutex_lock(&srv->mu);
      int stop = srv->stopping;
      pthread_mutex_unlock(&srv->mu);
      if (stop) break;
      continue;
    }
    KvConnArg* ca = (KvConnArg*)malloc(sizeof(KvConnArg));
    if (!ca) {
      close(cfd);
      continue;
    }
    ca->srv = srv;
    ca->client_fd = cfd;
    pthread_mutex_lock(&srv->mu);
    if (srv->stopping) {
      pthread_mutex_unlock(&srv->mu);
      free(ca);
      close(cfd);
      break;
    }
    srv->active_handlers += 1;
    pthread_mutex_unlock(&srv->mu);

    pthread_t th;
    if (pthread_create(&th, NULL, kv_handle_connection, ca) != 0) {
      pthread_mutex_lock(&srv->mu);
      srv->active_handlers -= 1;
      pthread_mutex_unlock(&srv->mu);
      free(ca);
      close(cfd);
    } else {
      pthread_detach(th);
    }
  }
  return NULL;
}

uint64_t hemax_kv_server_start(const char* bind_host, uint32_t port, uint32_t* actual_port) {
  if (port > 65535u) return 0;
  struct addrinfo hints;
  memset(&hints, 0, sizeof(hints));
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;
  char port_buf[16];
  snprintf(port_buf, sizeof(port_buf), "%u", port);
  const char* host = (bind_host && bind_host[0] != '\0') ? bind_host : "0.0.0.0";
  struct addrinfo* res = NULL;
  if (getaddrinfo(host, port_buf, &hints, &res) != 0 || !res) return 0;

  int lfd = -1;
  for (struct addrinfo* rp = res; rp != NULL; rp = rp->ai_next) {
    lfd = socket(rp->ai_family, rp->ai_socktype | SOCK_CLOEXEC, rp->ai_protocol);
    if (lfd < 0) continue;
    int one = 1;
    (void)setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (bind(lfd, rp->ai_addr, rp->ai_addrlen) == 0 && listen(lfd, 128) == 0) {
      break;
    }
    close(lfd);
    lfd = -1;
  }
  freeaddrinfo(res);
  if (lfd < 0) return 0;

  struct sockaddr_in bound;
  socklen_t blen = sizeof(bound);
  if (getsockname(lfd, (struct sockaddr*)&bound, &blen) != 0) {
    close(lfd);
    return 0;
  }
  uint16_t bound_port = ntohs(bound.sin_port);

  KvServer* srv = (KvServer*)calloc(1, sizeof(KvServer));
  if (!srv) {
    close(lfd);
    return 0;
  }
  srv->listen_fd = lfd;
  srv->port = bound_port;
  pthread_mutex_init(&srv->mu, NULL);
  pthread_condattr_t attr;
  pthread_condattr_init(&attr);
  pthread_condattr_setclock(&attr, CLOCK_MONOTONIC);
  pthread_cond_init(&srv->cv, &attr);
  pthread_condattr_destroy(&attr);

  if (pthread_create(&srv->accept_thread, NULL, kv_accept_loop, srv) != 0) {
    pthread_cond_destroy(&srv->cv);
    pthread_mutex_destroy(&srv->mu);
    close(lfd);
    free(srv);
    return 0;
  }
  if (actual_port) *actual_port = (uint32_t)bound_port;
  return (uint64_t)(uintptr_t)srv;
}

void hemax_kv_server_stop(uint64_t handle) {
  if (handle == 0) return;
  KvServer* srv = (KvServer*)(uintptr_t)handle;
  pthread_mutex_lock(&srv->mu);
  srv->stopping = 1;
  int lfd = srv->listen_fd;
  srv->listen_fd = -1;
  pthread_cond_broadcast(&srv->cv);
  pthread_mutex_unlock(&srv->mu);

  if (lfd >= 0) {
    shutdown(lfd, SHUT_RDWR);
    close(lfd);
  }
  pthread_join(srv->accept_thread, NULL);

  pthread_mutex_lock(&srv->mu);
  struct timespec deadline = monotonic_deadline_ms(5000);
  while (srv->active_handlers > 0) {
    if (pthread_cond_timedwait(&srv->cv, &srv->mu, &deadline) == ETIMEDOUT) break;
  }
  KvEntry* e = srv->head;
  srv->head = NULL;
  pthread_mutex_unlock(&srv->mu);

  while (e) {
    KvEntry* next = e->next;
    free(e->key);
    free(e->val);
    free(e);
    e = next;
  }
  pthread_cond_destroy(&srv->cv);
  pthread_mutex_destroy(&srv->mu);
  free(srv);
}

/* -------------------- Coordinator Client & PJRT Callbacks -------------------- */

typedef struct {
  char* host;
  uint16_t port;
} KvClient;

uint64_t hemax_kv_client_new(const char* host, uint32_t port) {
  if (!host || host[0] == '\0' || port == 0 || port > 65535u) return 0;
  KvClient* c = (KvClient*)calloc(1, sizeof(KvClient));
  if (!c) return 0;
  c->host = strdup(host);
  if (!c->host) {
    free(c);
    return 0;
  }
  c->port = (uint16_t)port;
  return (uint64_t)(uintptr_t)c;
}

void hemax_kv_client_free(uint64_t handle) {
  if (handle == 0) return;
  KvClient* c = (KvClient*)(uintptr_t)handle;
  free(c->host);
  free(c);
}

static int kv_connect_retry(const KvClient* c, int connect_timeout_ms) {
  struct addrinfo hints;
  memset(&hints, 0, sizeof(hints));
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  char port_buf[16];
  snprintf(port_buf, sizeof(port_buf), "%u", (unsigned)c->port);
  struct addrinfo* res = NULL;
  if (getaddrinfo(c->host, port_buf, &hints, &res) != 0 || !res) return -1;

  struct timespec deadline = monotonic_deadline_ms(connect_timeout_ms);
  int fd = -1;
  for (;;) {
    for (struct addrinfo* rp = res; rp != NULL; rp = rp->ai_next) {
      int s = socket(rp->ai_family, rp->ai_socktype | SOCK_CLOEXEC, rp->ai_protocol);
      if (s < 0) continue;
      set_socket_timeout(s, 10000);
      if (connect(s, rp->ai_addr, rp->ai_addrlen) == 0) {
        fd = s;
        break;
      }
      close(s);
    }
    if (fd >= 0) break;
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    if (now.tv_sec > deadline.tv_sec ||
        (now.tv_sec == deadline.tv_sec && now.tv_nsec >= deadline.tv_nsec)) {
      break;
    }
    struct timespec sl = {0, 100000000L}; /* 100 ms */
    nanosleep(&sl, NULL);
  }
  freeaddrinfo(res);
  return fd;
}

static int kv_rpc(const KvClient* c, uint8_t op, uint32_t timeout_ms,
                  const uint8_t* key, size_t key_len,
                  const uint8_t* val, size_t val_len,
                  uint8_t** out_val, size_t* out_len) {
  if (!c || key_len > KV_MAX_BYTES || val_len > KV_MAX_BYTES) return KV_STATUS_ERROR;
  int connect_ms = (op == KV_OP_GET && timeout_ms > 0) ? (int)timeout_ms : 120000;
  int fd = kv_connect_retry(c, connect_ms);
  if (fd < 0) return KV_STATUS_ERROR;

  int io_timeout = (op == KV_OP_GET && timeout_ms > 0) ? ((int)timeout_ms + 10000) : 60000;
  set_socket_timeout(fd, io_timeout);

  uint8_t hdr[13];
  hdr[0] = op;
  write_be32(hdr + 1, timeout_ms);
  write_be32(hdr + 5, (uint32_t)key_len);
  write_be32(hdr + 9, (uint32_t)val_len);
  if (send_all(fd, hdr, sizeof(hdr)) != 0 ||
      (key_len > 0 && send_all(fd, key, key_len) != 0) ||
      (val_len > 0 && send_all(fd, val, val_len) != 0)) {
    close(fd);
    return KV_STATUS_ERROR;
  }

  uint8_t rhdr[5];
  if (recv_all(fd, rhdr, sizeof(rhdr)) != 0) {
    close(fd);
    return KV_STATUS_ERROR;
  }
  uint8_t status = rhdr[0];
  uint32_t rlen = read_be32(rhdr + 1);
  if (rlen > KV_MAX_BYTES) {
    close(fd);
    return KV_STATUS_ERROR;
  }
  uint8_t* rbuf = NULL;
  if (rlen > 0) {
    rbuf = (uint8_t*)malloc(rlen);
    if (!rbuf || recv_all(fd, rbuf, rlen) != 0) {
      free(rbuf);
      close(fd);
      return KV_STATUS_ERROR;
    }
  }
  close(fd);

  if (status == KV_STATUS_OK && out_val && out_len) {
    *out_val = rbuf;
    *out_len = (size_t)rlen;
  } else {
    free(rbuf);
  }
  return (int)status;
}

int32_t hemax_kv_client_put(uint64_t handle, const uint8_t* key, size_t key_len,
                            const uint8_t* val, size_t val_len) {
  KvClient* c = (KvClient*)(uintptr_t)handle;
  return (int32_t)kv_rpc(c, KV_OP_PUT, 0, key, key_len, val, val_len, NULL, NULL);
}

int32_t hemax_kv_client_get(uint64_t handle, const uint8_t* key, size_t key_len,
                            int32_t timeout_ms, uint64_t* out_ptr, uint64_t* out_len) {
  KvClient* c = (KvClient*)(uintptr_t)handle;
  uint8_t* buf = NULL;
  size_t len = 0;
  uint32_t tms = timeout_ms > 0 ? (uint32_t)timeout_ms : 0u;
  int st = kv_rpc(c, KV_OP_GET, tms, key, key_len, NULL, 0, &buf, &len);
  if (st == KV_STATUS_OK) {
    if (out_ptr) *out_ptr = (uint64_t)(uintptr_t)buf;
    else free(buf);
    if (out_len) *out_len = (uint64_t)len;
  }
  return (int32_t)st;
}

int32_t hemax_kv_client_try_get(uint64_t handle, const uint8_t* key, size_t key_len,
                                uint64_t* out_ptr, uint64_t* out_len) {
  KvClient* c = (KvClient*)(uintptr_t)handle;
  uint8_t* buf = NULL;
  size_t len = 0;
  int st = kv_rpc(c, KV_OP_TRY_GET, 0, key, key_len, NULL, 0, &buf, &len);
  if (st == KV_STATUS_OK) {
    if (out_ptr) *out_ptr = (uint64_t)(uintptr_t)buf;
    else free(buf);
    if (out_len) *out_len = (uint64_t)len;
  }
  return (int32_t)st;
}

int32_t hemax_kv_client_del(uint64_t handle, const uint8_t* key, size_t key_len) {
  KvClient* c = (KvClient*)(uintptr_t)handle;
  return (int32_t)kv_rpc(c, KV_OP_DEL, 0, key, key_len, NULL, 0, NULL, NULL);
}

static void hemax_kv_value_deleter(char* value) {
  free(value);
}

static void* make_cb_error(HemaxPjrtCallbackError* cb, HemaxPjrtErrorCode code,
                           const char* msg) {
  if (!cb || !*cb) return NULL;
  return (*cb)(code, msg, strlen(msg));
}

static void* hemax_pjrt_kv_get(HemaxPjrtKvGetArgs* args) {
  if (!args || !args->user_arg) {
    return make_cb_error(args ? args->callback_error : NULL,
                         HEMAX_PJRT_ERR_INTERNAL, "null kv client in kv_get");
  }
  KvClient* c = (KvClient*)args->user_arg;
  uint8_t* buf = NULL;
  size_t len = 0;
  uint32_t tms = args->timeout_in_ms > 0 ? (uint32_t)args->timeout_in_ms : 300000u;
  int st = kv_rpc(c, KV_OP_GET, tms, (const uint8_t*)args->key, args->key_size,
                  NULL, 0, &buf, &len);
  if (st == KV_STATUS_OK) {
    args->value = (char*)buf;
    args->value_size = len;
    args->value_deleter_callback = hemax_kv_value_deleter;
    return NULL;
  }
  if (st == KV_STATUS_TIMEOUT) {
    return make_cb_error(args->callback_error, HEMAX_PJRT_ERR_DEADLINE_EXCEEDED,
                         "hemax kv_get timed out");
  }
  return make_cb_error(args->callback_error, HEMAX_PJRT_ERR_UNAVAILABLE,
                       "hemax kv_get failed");
}

static void* hemax_pjrt_kv_try_get(HemaxPjrtKvTryGetArgs* args) {
  if (!args || !args->user_arg) {
    return make_cb_error(args ? args->callback_error : NULL,
                         HEMAX_PJRT_ERR_INTERNAL, "null kv client in kv_try_get");
  }
  KvClient* c = (KvClient*)args->user_arg;
  uint8_t* buf = NULL;
  size_t len = 0;
  int st = kv_rpc(c, KV_OP_TRY_GET, 0, (const uint8_t*)args->key, args->key_size,
                  NULL, 0, &buf, &len);
  if (st == KV_STATUS_OK) {
    args->value = (char*)buf;
    args->value_size = len;
    args->value_deleter_callback = hemax_kv_value_deleter;
    return NULL;
  }
  if (st == KV_STATUS_NOT_FOUND) {
    return make_cb_error(args->callback_error, HEMAX_PJRT_ERR_NOT_FOUND,
                         "hemax kv_try_get key not found");
  }
  return make_cb_error(args->callback_error, HEMAX_PJRT_ERR_UNAVAILABLE,
                       "hemax kv_try_get failed");
}

static void* hemax_pjrt_kv_put(HemaxPjrtKvPutArgs* args) {
  if (!args || !args->user_arg) {
    return make_cb_error(args ? args->callback_error : NULL,
                         HEMAX_PJRT_ERR_INTERNAL, "null kv client in kv_put");
  }
  KvClient* c = (KvClient*)args->user_arg;
  int st = kv_rpc(c, KV_OP_PUT, 0, (const uint8_t*)args->key, args->key_size,
                  (const uint8_t*)args->value, args->value_size, NULL, NULL);
  if (st == KV_STATUS_OK) return NULL;
  return make_cb_error(args->callback_error, HEMAX_PJRT_ERR_UNAVAILABLE,
                       "hemax kv_put failed");
}

uint64_t hemax_kv_get_callback_ptr(void) {
  return (uint64_t)(uintptr_t)&hemax_pjrt_kv_get;
}

uint64_t hemax_kv_try_get_callback_ptr(void) {
  return (uint64_t)(uintptr_t)&hemax_pjrt_kv_try_get;
}

uint64_t hemax_kv_put_callback_ptr(void) {
  return (uint64_t)(uintptr_t)&hemax_pjrt_kv_put;
}
