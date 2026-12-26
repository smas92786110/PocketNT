#include "../syscall.hpp"
#include "session.hpp"

#include <errno.h>
#include <fcntl.h>
#include <linux/futex.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../../../driver/common/sound.hpp"
#include "../log.hpp"
#include "../oldlinux.hpp"
#include "../spawn.hpp"
#include "../vm.hpp"
#include "host.hpp"

namespace pn::win32k {

namespace {

constexpr u64 kMagic = 0x3130534553544E50ull;
constexpr u64 kBlockMagic = 0x4B4C42;
constexpr int kBins = 176;

struct Root {
    u64 magic;
    std::atomic<u32> lock_word;  // 0 free, 1 held, 2 held with waiters
    std::atomic<u32> owner;      // host thread id
    u32 depth;
    u32 service;                 // what the holder is doing, for the log
    ShmLock heap;
    u64 id;
    u64 bump;
    u64 bins[kBins];  // free blocks by size class, linked through their first word
    u64 slots[SLOT_COUNT];
};

struct Block {  // in front of every allocation
    u32 magic;
    u32 bin;
    u64 size;
};
static_assert(sizeof(Block) == 16);

Root* root() { return reinterpret_cast<Root*>(kSessionBase); }

long futex(std::atomic<u32>* w, int op, u32 val, const timespec* ts = nullptr) {
    return syscall(SYS_futex, reinterpret_cast<u32*>(w), op, val, ts, nullptr, 0);
}

// libc caches it, and corrects it in the child of a fork. A cache of our own did not: the session
// host, forked after the first use of the lock, went by the id of the thread that forked it, and
// the two were in each other's critical sections.
u32 self_tid() { return static_cast<u32>(gettid()); }

// A process that has ended keeps its id until its parent asks for its status: kill() finds it still.
bool thread_dead(u32 tid) {
    if (kill(static_cast<pid_t>(tid), 0) != 0) return errno == ESRCH;
    char path[40], line[256];
    std::snprintf(path, sizeof path, "/proc/%u/stat", tid);
    int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return errno == ENOENT;
    ssize_t n = ::read(fd, line, sizeof line - 1);
    ::close(fd);
    if (n <= 0) return n < 0 && errno == ESRCH;
    line[n] = 0;
    const char* state = std::strrchr(line, ')');
    return state && state[1] && (state[2] == 'Z' || state[2] == 'X');
}

// Size classes: 16-byte steps to 1 KB, then four steps per doubling.
int bin_of(u64 size, u64& rounded) {
    if (size <= 1024) {
        rounded = align_up(size ? size : 1, 16);
        return static_cast<int>(rounded / 16 - 1);
    }
    int lg = 63 - __builtin_clzll(size - 1);  // 2^lg < size <= 2^(lg+1)
    u64 step = 1ull << (lg - 2);
    u64 q = (size - 1 - (1ull << lg)) / step;  // 0..3
    rounded = (1ull << lg) + (q + 1) * step;
    return 64 + (lg - 10) * 4 + static_cast<int>(q);
}

}  // namespace

// ---- lock ---------------------------------------------------------------------------------

// The thread that ends this process, once nobody else here may hold a lock of the session: one that is
// held when its thread vanishes leaves what it guards half changed.
static std::atomic<u32> g_last_thread{0};

static bool too_late(u32 me) {
    u32 last = g_last_thread.load();
    return last && last != me;
}

[[noreturn]] static void park() {
    for (;;) ::pause();
}

void user_lock() {
    Root* r = root();
    u32 me = self_tid();
    if (r->owner.load(std::memory_order_relaxed) == me) {
        ++r->depth;
        return;
    }
    u32 free = 0, waited = 0, holder = 0;
    if (!r->lock_word.compare_exchange_strong(free, 1, std::memory_order_acquire)) {
        while (r->lock_word.exchange(2, std::memory_order_acquire) != 0) {
            timespec ts{0, 200 * 1000000};
            if (futex(&r->lock_word, FUTEX_WAIT, 2, &ts) == 0 || errno != ETIMEDOUT) continue;
            // A holder that was killed never lets go. What it was changing may be half
            // done; that is still better than a desktop that never moves again.
            u32 o = r->owner.load();
            if (o && thread_dead(o) && r->owner.compare_exchange_strong(o, me)) {
                logf("[session] took the user lock from dead thread %u", o);
                r->depth = 1;
                return;
            }
            // Only time without any change of hands counts: under load others get the lock first.
            if (o != holder) holder = o, waited = 0;
            if (++waited == 10 && o) {
                logf("[session] thread %u has waited 2 s for the user lock, which %u holds (depth %u) in %s", me, o,
                     r->depth, syscall_name(r->service));
                syscall(SYS_tkill, o, SIGUSR2);  // it logs where it is (trap.cpp)
            }
        }
    }
    r->owner.store(me, std::memory_order_relaxed);
    r->depth = 1;
    if (too_late(me)) {
        user_unlock();
        park();
    }
}

void user_lock_for(u32 service) {
    user_lock();
    root()->service = service;
}

void user_unlock() {
    Root* r = root();
    if (--r->depth) return;
    r->owner.store(0, std::memory_order_relaxed);
    if (r->lock_word.exchange(0, std::memory_order_release) == 2) futex(&r->lock_word, FUTEX_WAKE, 1);
}

bool user_lock_held() { return root()->owner.load(std::memory_order_relaxed) == self_tid(); }

u32 user_unlock_all() {
    Root* r = root();
    if (r->owner.load(std::memory_order_relaxed) != self_tid()) return 0;
    u32 d = r->depth;
    r->depth = 1;
    user_unlock();
    return d;
}

void user_relock(u32 depth) {
    if (!depth) return;
    user_lock();
    root()->depth = depth;
}

bool ShmLock::mine() const { return owner.load(std::memory_order_relaxed) == self_tid(); }

void ShmLock::lock() {
    u32 me = self_tid();
    if (owner.load(std::memory_order_relaxed) == me) {
        ++depth;
        return;
    }
    u32 free = 0, waited = 0;
    if (!word.compare_exchange_strong(free, 1, std::memory_order_acquire)) {
        while (word.exchange(2, std::memory_order_acquire) != 0) {
            timespec ts{0, 200 * 1000000};
            if (futex(&word, FUTEX_WAIT, 2, &ts) == 0 || errno != ETIMEDOUT) continue;
            u32 o = owner.load();
            if (++waited == 10) {
                logf("[session] thread %u has waited 2 s for a lock that %u holds (depth %u)", me, o, depth);
                syscall(SYS_tkill, o, SIGUSR2);  // it logs where it is (trap.cpp)
            }
            if (o && thread_dead(o) && owner.compare_exchange_strong(o, me)) {
                logf("[session] took a lock from dead thread %u", o);
                break;
            }
        }
    }
    owner.store(me, std::memory_order_relaxed);
    depth = 1;
    if (too_late(me)) {
        unlock();
        park();
    }
}

void ShmLock::unlock() {
    if (--depth) return;
    owner.store(0, std::memory_order_relaxed);
    if (word.exchange(0, std::memory_order_release) == 2) futex(&word, FUTEX_WAKE, 1);
}

void last_thread() {
    if (!root()) return;
    g_last_thread = self_tid();
    user_lock();
    user_unlock();
    root()->heap.lock();
    root()->heap.unlock();
}

u64 session_id() { return root()->id; }

struct HeapGuard {
    HeapGuard() { root()->heap.lock(); }
    ~HeapGuard() { root()->heap.unlock(); }
};

void ShmEvent::notify_all() {
    seq.fetch_add(1, std::memory_order_release);
    futex(&seq, FUTEX_WAKE, 0x7FFFFFFF);
}

void ShmEvent::wait(u32 seen, u64 ms) {
    timespec ts{static_cast<time_t>(ms / 1000), static_cast<long>(ms % 1000) * 1000000};
    futex(&seq, FUTEX_WAIT, seen, &ts);
}

// ---- memory -------------------------------------------------------------------------------

u64 shm_alloc(u64 size) {
    HeapGuard g;
    Root* r = root();
    u64 total;
    int bin = bin_of(size + sizeof(Block), total);
    if (bin >= kBins) fatal("session: a block of %llu bytes", (unsigned long long)size);
    u64 b = r->bins[bin];
    if (b && (!in_session(b) || (b & 15) || b + total > kSessionBase + kSessionSize)) {
        logf("[session] corrupted bin %d head %llx, resetting bin", bin, (unsigned long long)b);
        r->bins[bin] = 0;
        b = 0;
    }
    if (b) {
        u64 next = *reinterpret_cast<u64*>(b + sizeof(Block));
        if (next && (!in_session(next) || (next & 15) || next + total > kSessionBase + kSessionSize)) {
            logf("[session] corrupted bin %d next %llx, truncating bin", bin, (unsigned long long)next);
            next = 0;
        }
        r->bins[bin] = next;
    } else {
        if (r->bump + total > kSessionBase + kSessionSize) fatal("session: out of shared memory");
        b = r->bump;
        r->bump += total;
    }
    auto* h = reinterpret_cast<Block*>(b);
    h->magic = kBlockMagic;
    h->bin = static_cast<u32>(bin);
    h->size = total;
    std::memset(reinterpret_cast<void*>(b + sizeof(Block)), 0, size);
    return b + sizeof(Block);
}

void shm_free(u64 p) {
    if (!in_session(p) || (p & 15)) return;
    HeapGuard g;
    auto* h = reinterpret_cast<Block*>(p - sizeof(Block));
    if (h->magic != kBlockMagic || h->bin >= kBins) return;
    h->magic = 0;
    Root* r = root();
    // Large blocks give their pages back; the header page stays.
    if (h->size >= (256 << 10)) {
        u64 a = align_up(p + 8, kPage), e = align_down(p - sizeof(Block) + h->size, kPage);
        if (e > a) madvise(reinterpret_cast<void*>(a), e - a, MADV_REMOVE);
    }
    *reinterpret_cast<u64*>(p) = r->bins[h->bin];
    r->bins[h->bin] = p - sizeof(Block);
}

u64& session_slot(int i) { return root()->slots[i]; }

bool session_has(Slot i) { return root()->slots[i] != 0; }

bool process_alive(u32 pid) {
    pid_t p = static_cast<pid_t>(pid / 8);
    if (kill(p, 0) != 0) return errno != ESRCH;
    char path[48], buf[256];
    snprintf(path, sizeof path, "/proc/%d/stat", p);
    int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return true;
    ssize_t n = ::read(fd, buf, sizeof buf - 1);
    ::close(fd);
    if (n <= 0) return true;
    buf[n] = 0;
    const char* e = strrchr(buf, ')');
    return !e || (e[2] != 'Z' && e[2] != 'X');  // a zombie is gone
}

u64 now_ms() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<u64>(ts.tv_sec) * 1000 + static_cast<u64>(ts.tv_nsec) / 1000000;
}

// ---- start --------------------------------------------------------------------------------

// Splits off the first program. This process only waits, so that it ends with the session: a program
// may end before others that it had started for it, and whoever started us takes our end for theirs.
static void launch(pid_t host, int liveness_write) {
    pid_t me = getpid(), program = fork();
    if (program < 0) fatal("fork: %s", strerror(errno));
    if (program == 0) {
        prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (getppid() != me) _exit(1);
        return;
    }
    ::close(liveness_write);
    signal(SIGINT, SIG_IGN);
    signal(SIGQUIT, SIG_IGN);
    int status = 0;
    while (waitpid(program, &status, 0) < 0 && errno == EINTR) {}
    while (waitpid(host, nullptr, 0) < 0 && errno == EINTR) {}
    _exit(WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status));
}

static void map_session() {
    void* p = map_at(kSessionBase, kSessionSize, PROT_READ | PROT_WRITE, MAP_SHARED, kSessionFd);
    if (p != reinterpret_cast<void*>(kSessionBase)) fatal("cannot map the session: %s", strerror(errno));
}

static void keep_as(int fd, int want) {
    if (fd == want) return;
    if (dup2(fd, want) != want) fatal("session descriptor: %s", strerror(errno));  // not close-on-exec
    ::close(fd);
}

void session_init(int w, int h, const std::string& socket, const std::vector<std::string>& kernel_args) {
    const char* joined = getenv("POCKETNT_SESSION");
    if (joined && fcntl(kSessionFd, F_GETFD) >= 0) {
        map_session();
        if (root()->magic == kMagic) return;
        fatal("the session's memory is not ours");
    }
    int fd = static_cast<int>(syscall(SYS_memfd_create, "pocketnt-session", 0));
    if (fd < 0 || ftruncate(fd, static_cast<off_t>(kSessionSize)) != 0) fatal("memfd: %s", strerror(errno));
    keep_as(fd, kSessionFd);
    fd = static_cast<int>(syscall(SYS_memfd_create, "pocketnt-frame", 0));
    if (fd < 0 || ftruncate(fd, static_cast<off_t>(kFrameSize)) != 0) fatal("memfd: %s", strerror(errno));
    keep_as(fd, kFrameFd);
    fd = static_cast<int>(syscall(SYS_memfd_create, "pocketnt-sound", 0));
    if (fd < 0 || ftruncate(fd, static_cast<off_t>(sound::kSize)) != 0) fatal("memfd: %s", strerror(errno));
    keep_as(fd, kSoundFd);
    fd = static_cast<int>(syscall(SYS_memfd_create, "pocketnt-time", 0));
    if (fd < 0 || ftruncate(fd, kPage) != 0) fatal("memfd: %s", strerror(errno));
    keep_as(fd, kTimeFd);
    float whole = 1;
    pwrite(kSoundFd, &whole, sizeof whole, offsetof(sound::Shared, gain));
    map_session();
    Root* r = root();
    r->bump = align_up(kSessionBase + sizeof(Root), kPage);
    getentropy(&r->id, sizeof r->id);
    r->magic = kMagic;
    setenv("POCKETNT_SESSION", "1", 1);
    display_init(w, h);
    zygote_start();

    // The write end stays open in every process of the session; the host reads end of file
    // when the last is gone.
    int pfd[2];
    if (pipe(pfd) != 0) fatal("pipe: %s", strerror(errno));
    pid_t pid = -1;
    if (socket.empty()) {
        pid = fork();
        if (pid < 0) fatal("fork: %s", strerror(errno));
        if (pid > 0) {
            ::close(pfd[0]);
            launch(pid, pfd[1]);
            keep_as(pfd[1], kLivenessFd);
            return;
        }
        setsid();
        int null = ::open("/dev/null", O_RDWR);
        for (int k = 0; k < 3; ++k) dup2(null, k);
        ::close(pfd[1]);
        host_main(pfd[0], -1, w, h, "", kernel_args);
    }
    // Serving: this process is the host, and programs are started from it.
    host_main(pfd[0], pfd[1], w, h, socket, kernel_args);
}

void session_register() {
    u64 base = kSessionBase;
    munmap(reinterpret_cast<void*>(kSessionBase), kSessionSize);
    NTSTATUS s = AddressSpace::get().map_view(base, kSessionSize, MEM_MAPPED, PAGE_READWRITE, kSessionFd, 0, true, nullptr);
    if (!nt_success(s)) fatal("cannot map the session into the address space (0x%x)", s);
}

}  // namespace pn::win32k
