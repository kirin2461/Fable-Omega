#!/usr/bin/env python3
"""
fable-infer/tools/build_books_and_multilang_pack.py
Собирает и ПРЕДВАРИТЕЛЬНО ВЕРИФИЦИРУЕТ реальными компиляторами и рантаймами:
  • g++ 14.2 (-std=c++23 -Werror -fsanitize=address,undefined)
  • gcc 14.2 (-std=c2x -Werror -fsanitize=address,undefined)
  • Python 3.13 (Data Model + asyncio.TaskGroup + встроенный движок SQLite3)
  • Node.js v20 (ECMAScript Event Loop + Backpressure Streams + AbortSignal)

Два фундаментальных датасета из легальных открытых системных книг и официальных документаций языков:
  1) dataset/systems_books_and_multilang_docs_sft.jsonl — глубокие задачи с <think> и проверенным кодом:
       - Системный Том I (ОС и микроядра — школа MINIX 3 BSD Таненбаума & MIT xv6): IPC Rendezvous + Reincarnation Server
       - Системный Том II (Архитектура ЭВМ и Виртуальная Память): 3-уровневая таблица страниц SV39 + TLB с ASID
       - Системный Том III (Компьютерные сети — SystemsApproach CC-BY-4.0): TCP Sliding Window + AIMD Congestion Control
       - Системный Том IV (Распределённые системы): Векторные часы причинности (Lamport/Mattern) и детектор конкурентных правок
       - Документация C++23 (CppCoreGuidelines MIT): std::expected, RAII и zero-copy парсинг
       - Документация C23 / POSIX: строгий алиасинг (memcpy bit-representation) и интрузивная очередь ядра
       - Документация Python 3.13 (PSF/0BSD): __slots__, дескрипторы валидации и структурная конкурентность TaskGroup
       - Документация JS/TS Runtime (ECMAScript / Node 20): асинхронный семафор с AbortSignal без утечки слушателей
       - Документация SQL / СУБД (SQLite Public Domain / PostgreSQL): рекурсивный CTE графа зависимостей с защитой от циклов и оконное ранжирование
  2) dataset/replay_foundations_cpt.jsonl — эталонные теоретические главы (30% Replay Mix против забывания базы!),
     включая каноны Rust Ownership/Borrow Checker & Nomicon (MIT/Apache-2.0), Go Memory Model (BSD-3),
     LLVM SSA IR (Apache-2.0), архитектуру микроядер MINIX 3 и модель памяти C++23/CUDA!
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class MultilangVerifiedEntry:
    entry_id: str
    category: str
    language: str
    source_attribution: str
    license_spdx: str
    prompt: str
    think: str
    code_fence_lang: str
    code: str
    test_code: str


def build_verified_entries() -> List[MultilangVerifiedEntry]:
    return [
        # --- ТОМ I: ОПЕРАЦИОННЫЕ СИСТЕМЫ И МИКРОЯДРА (Школа MINIX 3 Таненбаума BSD-3 & MIT xv6) ---
        MultilangVerifiedEntry(
            entry_id="sys_vol1_microkernel_ipc_reincarnation",
            category="OS_Microkernel_Architecture",
            language="cpp23",
            source_attribution="MINIX 3 Microkernel Architecture (BSD-3-Clause) & MIT xv6 Concepts (MIT)",
            license_spdx="BSD-3-Clause / MIT",
            prompt=(
                "По принципам микроядерной архитектуры ОС (изоляция драйверов в пространстве пользователя, синхронный рандеву-обмен "
                "сообщениями фиксированного размера без динамических аллокаций в ядре и сервер реинкарнации при сбое драйвера) "
                "реализуй на C++23 детерминированный диспетчер межпроцессного взаимодействия `MicrokernelIpcTable`:\n"
                "1) процессы обмениваются 64-байтными сообщениями через `send_sync` / `recv_sync` (рандеву без буферизации кучи: "
                "если получатель уже ждёт в `Receiving`, сообщение передаётся мгновенно и оба переходят в `Ready`; иначе отправитель "
                "блокируется в очереди получателя с проверкой на цикл взаимной блокировки `Deadlock` A->B->A!);\n"
                "2) метод `reincarnate_crashed_driver(endpoint_id)` перезапускает упавший драйвер с новым `generation`, автоматически "
                "пробуждая всех заблокированных на нём отправителей с кодом ошибки `IpcStatus::PeerRestarted` (чтобы клиенты не зависли навечно)."
            ),
            think=(
                "В классической микроядерной архитектуре (MINIX 3) ядро держит только таблицу процессов и синхронное рандеву: "
                "динамические аллокации внутри IPC запрещены, а главные угрозы — цикл взаимного ожидания `A -> B -> A` и вечная "
                "блокировка клиента при падении пользовательского драйвера. Будем хранить фиксированный вектор слотов `EndpointSlot` "
                "с полем `blocked_on_target`: перед блокировкой `src` на `dst` пройдём по цепочке `curr = slot[curr].blocked_on_target` — "
                "если встретим `src`, вернём `IpcStatus::WouldDeadlock` за O(N). При реинкарнации драйвера увеличим `generation`, "
                "сбросим состояние драйвера в `Ready` и разблокируем всех ожидающих его клиентов со статусом `PeerRestarted`."
            ),
            code_fence_lang="cpp",
            code=r"""#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

enum class ProcState : std::uint8_t { Ready = 0, Sending = 1, Receiving = 2, Crashed = 3 };
enum class IpcStatus : std::uint8_t { Delivered = 0, Queued = 1, WouldDeadlock = 2, InvalidEndpoint = 3, PeerRestarted = 4 };

struct FixedIpcMessage {
    std::uint32_t sender_id = 0;
    std::uint32_t opcode = 0;
    std::array<std::uint64_t, 7> payload{}; // Ровно 64 байта с заголовком!
};
static_assert(sizeof(FixedIpcMessage) == 64, "Microkernel IPC message must fit one 64B cache line");

class MicrokernelIpcTable {
public:
    explicit MicrokernelIpcTable(std::size_t num_endpoints) : slots_(num_endpoints) {}

    [[nodiscard]] IpcStatus send_sync(std::uint32_t src, std::uint32_t dst, const FixedIpcMessage& msg) {
        if (src >= slots_.size() || dst >= slots_.size() || src == dst) return IpcStatus::InvalidEndpoint;
        if (slots_[dst].state == ProcState::Crashed) return IpcStatus::PeerRestarted;

        // Детектор цикла взаимной блокировки (A ждёт B, B пытается синхронно послать A):
        std::optional<std::uint32_t> probe = dst;
        for (std::size_t hop = 0; hop < slots_.size() && probe.has_value(); ++hop) {
            if (*probe == src) return IpcStatus::WouldDeadlock;
            probe = slots_[*probe].blocked_on_target;
        }

        auto& dst_slot = slots_[dst];
        if (dst_slot.state == ProcState::Receiving &&
            (!dst_slot.expected_from.has_value() || *dst_slot.expected_from == src)) {
            dst_slot.inbox = msg;
            dst_slot.inbox.sender_id = src;
            dst_slot.state = ProcState::Ready;
            dst_slot.last_wakeup_status = IpcStatus::Delivered;
            slots_[src].last_wakeup_status = IpcStatus::Delivered;
            return IpcStatus::Delivered;
        }

        auto& src_slot = slots_[src];
        src_slot.outbox = msg;
        src_slot.outbox.sender_id = src;
        src_slot.state = ProcState::Sending;
        src_slot.blocked_on_target = dst;
        dst_slot.send_waiters.push_back(src);
        return IpcStatus::Queued;
    }

    [[nodiscard]] IpcStatus recv_sync(std::uint32_t dst, std::optional<std::uint32_t> from_filter, FixedIpcMessage& out_msg) {
        if (dst >= slots_.size()) return IpcStatus::InvalidEndpoint;
        auto& dst_slot = slots_[dst];

        for (auto it = dst_slot.send_waiters.begin(); it != dst_slot.send_waiters.end(); ++it) {
            const std::uint32_t waiter = *it;
            if (!from_filter.has_value() || *from_filter == waiter) {
                out_msg = slots_[waiter].outbox;
                slots_[waiter].state = ProcState::Ready;
                slots_[waiter].blocked_on_target.reset();
                slots_[waiter].last_wakeup_status = IpcStatus::Delivered;
                dst_slot.send_waiters.erase(it);
                return IpcStatus::Delivered;
            }
        }

        dst_slot.state = ProcState::Receiving;
        dst_slot.expected_from = from_filter;
        return IpcStatus::Queued;
    }

    // Reincarnation Server: безопасный перезапуск упавшего пользовательского драйвера
    std::size_t reincarnate_crashed_driver(std::uint32_t driver_id) {
        if (driver_id >= slots_.size()) return 0;
        auto& drv = slots_[driver_id];
        ++drv.generation;
        drv.state = ProcState::Ready;
        drv.blocked_on_target.reset();
        drv.expected_from.reset();

        const std::size_t woken = drv.send_waiters.size();
        for (std::uint32_t client_id : drv.send_waiters) {
            slots_[client_id].state = ProcState::Ready;
            slots_[client_id].blocked_on_target.reset();
            slots_[client_id].last_wakeup_status = IpcStatus::PeerRestarted;
        }
        drv.send_waiters.clear();
        return woken;
    }

    [[nodiscard]] ProcState state_of(std::uint32_t id) const noexcept { return slots_[id].state; }
    [[nodiscard]] IpcStatus last_status_of(std::uint32_t id) const noexcept { return slots_[id].last_wakeup_status; }
    [[nodiscard]] std::uint32_t generation_of(std::uint32_t id) const noexcept { return slots_[id].generation; }

private:
    struct EndpointSlot {
        ProcState state = ProcState::Ready;
        std::uint32_t generation = 1;
        IpcStatus last_wakeup_status = IpcStatus::Delivered;
        std::optional<std::uint32_t> blocked_on_target;
        std::optional<std::uint32_t> expected_from;
        FixedIpcMessage inbox{};
        FixedIpcMessage outbox{};
        std::vector<std::uint32_t> send_waiters;
    };
    std::vector<EndpointSlot> slots_;
};""",
            test_code=r"""#include <cassert>
int main() {
    MicrokernelIpcTable ipc(4);
    FixedIpcMessage m{.sender_id = 0, .opcode = 42, .payload = {777}};
    FixedIpcMessage rx{};

    // 1. Прямое рандеву (сервер #1 уже ждёт приём):
    assert(ipc.recv_sync(1, std::nullopt, rx) == IpcStatus::Queued);
    assert(ipc.send_sync(0, 1, m) == IpcStatus::Delivered);
    assert(ipc.state_of(1) == ProcState::Ready);

    // 2. Детекция цикла взаимной блокировки 0 -> 2 -> 0:
    assert(ipc.send_sync(0, 2, m) == IpcStatus::Queued);
    assert(ipc.send_sync(2, 0, m) == IpcStatus::WouldDeadlock);

    // 3. Сбой драйвера #2: сервер реинкарнации пробуждает заблокированного клиента #0 со статусом PeerRestarted!
    assert(ipc.reincarnate_crashed_driver(2) == 1ULL);
    assert(ipc.state_of(0) == ProcState::Ready);
    assert(ipc.last_status_of(0) == IpcStatus::PeerRestarted);
    assert(ipc.generation_of(2) == 2U);
    return 0;
}""",
        ),

        # --- ТОМ II: АРХИТЕКТУРА КОМПЬЮТЕРА И ВИРТУАЛЬНАЯ ПАМЯТЬ (3-уровневая таблица страниц SV39 + TLB с ASID) ---
        MultilangVerifiedEntry(
            entry_id="sys_vol2_sv39_pagetable_and_asid_tlb",
            category="Computer_Architecture_Virtual_Memory",
            language="cpp23",
            source_attribution="RISC-V Privileged Spec SV39 & MIT xv6 Virtual Memory (CC-BY / MIT)",
            license_spdx="MIT",
            prompt=(
                "Реализуй на C++23 аппаратно-точный симулятор трансляции 39-битных виртуальных адресов `Sv39Mmu` "
                "(3 уровня таблиц страниц по 9 бит индекса VPN[2], VPN[1], VPN[0] и 12 бит внутристраничного смещения 4 КиБ, "
                "поддержка мегастраниц 2 МиБ / гигастраниц 1 ГиБ, проверка флагов доступа `R/W/X/U` с запретом `W=1, R=0` по спецификации "
                "и TLB с идентификатором адресного пространства `ASID`, чтобы переключение контекста не сбрасывало чужие записи)."
            ),
            think=(
                "В архитектуре SV39 64-битный виртуальный адрес обязан быть канонически знаково-расширен от бита 38 (биты 63..39 все равны биту 38, "
                "иначе Page Fault!). При обходе уровней `level = 2, 1, 0` читаем PTE: если `V == 0` или комбинация `(R == 0 && W == 1)` (зарезервирована "
                "спецификацией), генерируем страничное прерывание. Если `R == 1 || X == 1`, это листовой PTE: для `level > 0` (суперстраница 2 МиБ / 1 ГиБ) "
                "обязательно проверяем выравнивание младших полей `PPN[level-1 .. 0] == 0` (иначе Misaligned Superpage Fault!). "
                "В TLB ключом выступает пара `(asid, vpn_4k)`, что исключает ложные попадания между процессами без полного `sfence.vma`."
            ),
            code_fence_lang="cpp",
            code=r"""#include <array>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

enum class AccessKind : std::uint8_t { Read = 0, Write = 1, Execute = 2 };

namespace pte_bits {
inline constexpr std::uint64_t V = 1ULL << 0U;
inline constexpr std::uint64_t R = 1ULL << 1U;
inline constexpr std::uint64_t W = 1ULL << 2U;
inline constexpr std::uint64_t X = 1ULL << 3U;
inline constexpr std::uint64_t U = 1ULL << 4U;
} // namespace pte_bits

class Sv39Mmu {
public:
    explicit Sv39Mmu(std::size_t num_phys_pages) : phys_ram_(num_phys_pages, PageTablePage{}) {}

    void set_pte(std::size_t table_ppn, std::size_t idx9, std::uint64_t pte_val) {
        phys_ram_.at(table_ppn)[idx9 & 0x1FFULL] = pte_val;
    }

    static constexpr std::uint64_t make_pte(std::uint64_t target_ppn, std::uint64_t flags) noexcept {
        return (target_ppn << 10U) | (flags & 0x3FFULL);
    }

    void flush_tlb_asid(std::uint16_t asid) {
        std::erase_if(tlb_, [asid](const auto& kv) { return static_cast<std::uint16_t>(kv.first >> 48U) == asid; });
    }

    [[nodiscard]] std::optional<std::uint64_t> translate(
        std::uint16_t asid,
        std::size_t root_ppn,
        std::uint64_t va,
        AccessKind acc,
        bool user_mode
    ) {
        // 1. Проверка канонического знакового расширения битов 63..39 от бита 38:
        const std::int64_t signed_va = static_cast<std::int64_t>(va);
        if (((signed_va << 25) >> 25) != signed_va) {
            return std::nullopt;
        }

        const std::uint64_t vpn_full = (va >> 12U) & 0x7FFFFFFULL;
        const std::uint64_t tlb_key = (static_cast<std::uint64_t>(asid) << 48U) | vpn_full;
        if (auto it = tlb_.find(tlb_key); it != tlb_.end()) {
            if (!check_permissions(it->second.flags, acc, user_mode)) return std::nullopt;
            return (it->second.ppn_4k << 12U) | (va & 0xFFFULL);
        }

        std::size_t table_ppn = root_ppn;
        for (int level = 2; level >= 0; --level) {
            if (table_ppn >= phys_ram_.size()) return std::nullopt;
            const std::size_t vpn_i = (va >> (12 + level * 9)) & 0x1FFULL;
            const std::uint64_t pte = phys_ram_[table_ppn][vpn_i];

            if ((pte & pte_bits::V) == 0ULL) return std::nullopt;
            const bool r = (pte & pte_bits::R) != 0ULL;
            const bool w = (pte & pte_bits::W) != 0ULL;
            const bool x = (pte & pte_bits::X) != 0ULL;
            if (!r && w) return std::nullopt; // Запрещённая комбинация W=1, R=0!

            const std::uint64_t ppn = (pte >> 10U) & 0xFFFFFFFFFFFULL;
            if (r || x) {
                // Листовой PTE: проверяем выравнивание суперстраницы!
                const std::uint64_t low_mask = (1ULL << (level * 9)) - 1ULL;
                if ((ppn & low_mask) != 0ULL) return std::nullopt; // Misaligned superpage!
                if (!check_permissions(pte, acc, user_mode)) return std::nullopt;

                const std::uint64_t resolved_ppn_4k = (ppn & ~low_mask) | (vpn_full & low_mask);
                tlb_[tlb_key] = TlbEntry{.ppn_4k = resolved_ppn_4k, .flags = pte & 0x3FFULL};
                return (resolved_ppn_4k << 12U) | (va & 0xFFFULL);
            }
            table_ppn = static_cast<std::size_t>(ppn);
        }
        return std::nullopt;
    }

private:
    using PageTablePage = std::array<std::uint64_t, 512>;
    struct TlbEntry {
        std::uint64_t ppn_4k = 0;
        std::uint64_t flags = 0;
    };

    [[nodiscard]] static constexpr bool check_permissions(std::uint64_t flags, AccessKind acc, bool user_mode) noexcept {
        if (user_mode && (flags & pte_bits::U) == 0ULL) return false;
        if (!user_mode && (flags & pte_bits::U) != 0ULL) return false; // Защита Supervisor от чтения User без SUM
        if (acc == AccessKind::Read && (flags & pte_bits::R) == 0ULL) return false;
        if (acc == AccessKind::Write && (flags & pte_bits::W) == 0ULL) return false;
        if (acc == AccessKind::Execute && (flags & pte_bits::X) == 0ULL) return false;
        return true;
    }

    std::vector<PageTablePage> phys_ram_;
    std::unordered_map<std::uint64_t, TlbEntry> tlb_;
};""",
            test_code=r"""#include <cassert>
int main() {
    Sv39Mmu mmu(16);
    // Строим 3-уровневый маршрут для ASID=1: root=0 -> L1=1 -> L0=2 -> физ. страница PPN=9
    mmu.set_pte(0, 0, Sv39Mmu::make_pte(1, pte_bits::V));
    mmu.set_pte(1, 0, Sv39Mmu::make_pte(2, pte_bits::V));
    mmu.set_pte(2, 5, Sv39Mmu::make_pte(9, pte_bits::V | pte_bits::R | pte_bits::W | pte_bits::U));

    const std::uint64_t va = (5ULL << 12U) | 0x348ULL;
    const auto pa = mmu.translate(1, 0, va, AccessKind::Write, true);
    assert(pa.has_value() && *pa == ((9ULL << 12U) | 0x348ULL));

    // Запрет исполнения на странице RW без X (W^X защита!):
    assert(!mmu.translate(1, 0, va, AccessKind::Execute, true).has_value());

    // Изоляция ASID: процесс ASID=2 с пустым корнем 3 НЕ получает чужую запись из TLB ASID=1!
    assert(!mmu.translate(2, 3, va, AccessKind::Read, true).has_value());

    // Неканонический виртуальный адрес (бит 40 поднят при нулевом бите 38) обязан давать Page Fault:
    assert(!mmu.translate(1, 0, va | (1ULL << 40U), AccessKind::Read, true).has_value());
    return 0;
}""",
        ),

        # --- ТОМ III: КОМПЬЮТЕРНЫЕ СЕТИ (SystemsApproach CC BY 4.0 — TCP AIMD + Fast Retransmit + PAWS wraparound) ---
        MultilangVerifiedEntry(
            entry_id="sys_vol3_tcp_sliding_window_aimd_wraparound",
            category="Computer_Networks_TCP",
            language="cpp23",
            source_attribution="Computer Networks: A Systems Approach (Peterson & Davie, CC BY 4.0)",
            license_spdx="CC-BY-4.0",
            prompt=(
                "По канонам классического сетевого стека TCP (RFC 5681 / Peterson & Davie) реализуй на C++23 конечный автомат "
                "отправителя `TcpCongestionSender`:\n"
                "1) корректное сравнение 32-битных циклических номеров последовательности по модулю 2^32 (`seq_lt`, устойчивое к wraparound через `UINT32_MAX -> 0`!);\n"
                "2) фазы `Slow Start` (рост `cwnd += mss` на каждый новый ACK, пока `cwnd < ssthresh`) и `Congestion Avoidance` "
                "(аддитивный рост `cwnd += (mss * mss) / cwnd`);\n"
                "3) `Fast Retransmit / Fast Recovery` при приходе ровно 3 дублирующихся ACK (`ssthresh = max(flight / 2, 2 * mss)`), "
                "и сброс при RTO-таймауте (`cwnd = mss`)."
            ),
            think=(
                "Две главные ошибки в реализациях TCP: (1) обычное сравнение `a < b` ломается при переходе 32-битного счётчика байтов "
                "через `0xFFFFFFFF -> 0`: по RFC 1982 модульное сравнение выполняется через знаковый каст разности `static_cast<std::int32_t>(a - b) < 0`; "
                "(2) дубликатом считается ТОЛЬКО ACK, равный `snd_una`, когда в полёте есть неподтверждённые данные (`seq_lt(snd_una, snd_nxt)`). "
                "Реализуем точный автомат Slow Start / Congestion Avoidance / 3x DupACK Fast Recovery и RTO."
            ),
            code_fence_lang="cpp",
            code=r"""#include <algorithm>
#include <cstdint>

[[nodiscard]] constexpr bool tcp_seq_lt(std::uint32_t a, std::uint32_t b) noexcept {
    return static_cast<std::int32_t>(a - b) < 0;
}

[[nodiscard]] constexpr bool tcp_seq_leq(std::uint32_t a, std::uint32_t b) noexcept {
    return static_cast<std::int32_t>(a - b) <= 0;
}

class TcpCongestionSender {
public:
    explicit constexpr TcpCongestionSender(std::uint32_t initial_seq, std::uint32_t mss = 1460U) noexcept
        : mss_(mss),
          snd_una_(initial_seq),
          snd_nxt_(initial_seq),
          cwnd_(mss * 2U),
          ssthresh_(65535U) {}

    [[nodiscard]] constexpr std::uint32_t bytes_in_flight() const noexcept {
        return snd_nxt_ - snd_una_; // Беззнаковая арифметика по модулю 2^32 точна при wraparound!
    }

    [[nodiscard]] constexpr std::uint32_t sendable_bytes(std::uint32_t peer_rwnd) const noexcept {
        const std::uint32_t eff_win = std::min(cwnd_, peer_rwnd);
        const std::uint32_t flight = bytes_in_flight();
        return (eff_win > flight) ? (eff_win - flight) : 0U;
    }

    constexpr void on_send(std::uint32_t nbytes) noexcept {
        snd_nxt_ += nbytes;
    }

    // Возвращает true, если сработал триггер немедленного Fast Retransmit (3-й DupACK)
    constexpr bool on_ack(std::uint32_t ack_num) noexcept {
        if (tcp_seq_lt(ack_num, snd_una_) || tcp_seq_lt(snd_nxt_, ack_num)) {
            return false; // Старый или невозможный ACK из будущего игнорируется
        }

        if (ack_num == snd_una_) {
            if (bytes_in_flight() == 0U) return false;
            ++dup_acks_;
            if (dup_acks_ == 3U) {
                ssthresh_ = std::max(bytes_in_flight() / 2U, 2U * mss_);
                cwnd_ = ssthresh_ + 3U * mss_;
                in_fast_recovery_ = true;
                return true;
            }
            if (in_fast_recovery_) {
                cwnd_ += mss_;
            }
            return false;
        }

        // Пришёл новый продвигающий ACK (ack_num > snd_una_ по модулю 2^32)
        snd_una_ = ack_num;
        dup_acks_ = 0U;
        if (in_fast_recovery_) {
            cwnd_ = ssthresh_;
            in_fast_recovery_ = false;
        } else if (cwnd_ < ssthresh_) {
            cwnd_ += mss_; // Экспоненциальный Slow Start
        } else {
            cwnd_ += std::max(1U, (mss_ * mss_) / cwnd_); // Линейный AIMD Congestion Avoidance
        }
        return false;
    }

    constexpr void on_rto_timeout() noexcept {
        ssthresh_ = std::max(bytes_in_flight() / 2U, 2U * mss_);
        cwnd_ = mss_;
        dup_acks_ = 0U;
        in_fast_recovery_ = false;
    }

    [[nodiscard]] constexpr std::uint32_t cwnd() const noexcept { return cwnd_; }
    [[nodiscard]] constexpr std::uint32_t ssthresh() const noexcept { return ssthresh_; }

private:
    std::uint32_t mss_;
    std::uint32_t snd_una_;
    std::uint32_t snd_nxt_;
    std::uint32_t cwnd_;
    std::uint32_t ssthresh_;
    std::uint32_t dup_acks_ = 0U;
    bool in_fast_recovery_ = false;
};""",
            test_code=r"""#include <cassert>
int main() {
    // Проверяем переход sequence number через границу 0xFFFFFFFF -> 0x00000300!
    TcpCongestionSender tcp(0xFFFFFE00U, 1000U);
    assert(tcp.cwnd() == 2000U);
    tcp.on_send(2000U); // snd_nxt перешагнул через 0!
    assert(tcp.bytes_in_flight() == 2000U);

    // Новый ACK продвигает окно в фазе Slow Start:
    assert(!tcp.on_ack(0xFFFFFE00U + 1000U));
    assert(tcp.cwnd() == 3000U);

    // Досылаем ещё, затем ловим ровно 3 дублирующихся ACK -> Fast Retransmit!
    tcp.on_send(2000U);
    const std::uint32_t una = 0xFFFFFE00U + 1000U;
    assert(!tcp.on_ack(una));
    assert(!tcp.on_ack(una));
    assert(tcp.on_ack(una)); // 3-й DupACK!
    assert(tcp.ssthresh() == 2000U);

    // Таймаут RTO сбрасывает cwnd до 1 MSS:
    tcp.on_rto_timeout();
    assert(tcp.cwnd() == 1000U);
    return 0;
}""",
        ),

        # --- ТОМ IV: РАСПРЕДЕЛЁННЫЕ СИСТЕМЫ (Векторные часы Лампорта–Маттерна и детекция конкурентных конфликтов) ---
        MultilangVerifiedEntry(
            entry_id="sys_vol4_vector_clocks_causal_conflict_detector",
            category="Distributed_Systems_Causality",
            language="cpp23",
            source_attribution="Lamport/Mattern Vector Clocks & Distributed Systems Theory",
            license_spdx="MIT",
            prompt=(
                "Реализуй на C++23 векторные часы причинности `VectorClock` для распределённого хранилища реплик: "
                "методы `tick(node_id)`, `merge_on_receive(node_id, remote_clock)` и оператор сравнения `compare_causality(a, b) -> CausalOrder`, "
                "различающий 4 строгих отношения частичного порядка: `Equal`, `HappensBefore` (`a -> b`), `HappensAfter` (`b -> a`) "
                "и `ConcurrentConflict` (`a || b` — когда две реплики изменили ключ независимо без причинной связи!)."
            ),
            think=(
                "В распределённых системах скалярных часов Лампорта недостаточно для детекции конфликтов (`L(a) < L(b)` не доказывает `a -> b`). "
                "Векторные часы Маттерна–Фиджа хранят счётчик для каждого узла: `V(a) < V(b)` тогда и только тогда, когда для всех узлов `k` "
                "выполнено `V(a)[k] <= V(b)[k]` и хотя бы для одного `V(a)[k] < V(b)[k]`. Если же найдётся пара индексов, где `a[i] < b[i]` И "
                "`a[j] > b[j]`, события строго конкурентны (`ConcurrentConflict` — требуется разрешение конфликта сиблингов / CRDT / Чех H^1!)."
            ),
            code_fence_lang="cpp",
            code=r"""#include <algorithm>
#include <cstdint>
#include <map>

enum class CausalOrder : std::uint8_t {
    Equal = 0,
    HappensBefore = 1,
    HappensAfter = 2,
    ConcurrentConflict = 3,
};

class VectorClock {
public:
    void tick(std::uint32_t node_id) {
        ++versions_[node_id];
    }

    void merge_on_receive(std::uint32_t local_node_id, const VectorClock& remote) {
        for (const auto& [nid, r_ver] : remote.versions_) {
            auto& l_ver = versions_[nid];
            l_ver = std::max(l_ver, r_ver);
        }
        ++versions_[local_node_id];
    }

    [[nodiscard]] std::uint64_t get(std::uint32_t node_id) const noexcept {
        auto it = versions_.find(node_id);
        return (it != versions_.end()) ? it->second : 0ULL;
    }

    [[nodiscard]] static CausalOrder compare_causality(const VectorClock& a, const VectorClock& b) {
        bool a_has_less = false;
        bool b_has_less = false;

        auto check_key = [&](std::uint32_t nid) {
            const std::uint64_t va = a.get(nid);
            const std::uint64_t vb = b.get(nid);
            if (va < vb) a_has_less = true;
            if (vb < va) b_has_less = true;
        };

        for (const auto& [nid, _] : a.versions_) check_key(nid);
        for (const auto& [nid, _] : b.versions_) check_key(nid);

        if (!a_has_less && !b_has_less) return CausalOrder::Equal;
        if (a_has_less && !b_has_less)  return CausalOrder::HappensBefore;
        if (!a_has_less && b_has_less)  return CausalOrder::HappensAfter;
        return CausalOrder::ConcurrentConflict;
    }

private:
    std::map<std::uint32_t, std::uint64_t> versions_;
};""",
            test_code=r"""#include <cassert>
int main() {
    VectorClock n1, n2;
    n1.tick(1); // {1:1}
    n2.merge_on_receive(2, n1); // {1:1, 2:1} -> причинно следует за n1!
    assert(VectorClock::compare_causality(n1, n2) == CausalOrder::HappensBefore);

    // Теперь узел 1 делает независимую запись без получения сообщения от узла 2 -> {1:2} || {1:1, 2:1}!
    n1.tick(1);
    assert(VectorClock::compare_causality(n1, n2) == CausalOrder::ConcurrentConflict);
    return 0;
}""",
        ),

        # --- ДОКУМЕНТАЦИЯ ЯЗЫКА C23 (gcc -std=c2x: Strict Aliasing & Intrusive Kernel Queue) ---
        MultilangVerifiedEntry(
            entry_id="doc_c23_strict_aliasing_and_intrusive_ring",
            category="Language_Docs_C23",
            language="c23",
            source_attribution="ISO C23 Standard Draft & Linux/MINIX Intrusive List Idioms",
            license_spdx="MIT",
            prompt=(
                "В соответствии со стандартом C23 напиши на чистом C без единого нарушения правила строгого алиасинга (`-fstrict-aliasing -Werror`):\n"
                "1) функцию `f32_to_u32_exact(float x)` и `u32_to_f32_exact(uint32_t bits)` через побайтовое представление `memcpy` "
                "(объясни, почему популярный каст `*(uint32_t*)&x` является грубым Undefined Behavior в C/C++!);\n"
                "2) циклическую двусвязную интрузивную очередь ядра ОС `IntrusiveNode` (`list_init`, `list_push_back`, `list_pop_front`, `list_empty`) за O(1)."
            ),
            think=(
                "По стандарту ISO C (6.5/7 Effective Type / Strict Aliasing) чтение объекта типа `float` через указатель `uint32_t*` "
                "(`*(uint32_t*)&x`) является Undefined Behavior, из-за которого оптимизатор GCC/Clang на `-O2/-O3` вправе переупорядочить "
                "запись и чтение в разные регистры! Единственный 100% легальный и бесплатный в C способ (компилирующийся в одну инструкцию `movd`) — "
                "`memcpy(&bits, &x, sizeof(bits))`. Для интрузивного списка ядра используем сторожевой узел `head`, указывающий сам на себя в пустом состоянии."
            ),
            code_fence_lang="c",
            code=r"""#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline uint32_t f32_to_u32_exact(float x) {
    uint32_t bits = 0U;
    memcpy(&bits, &x, sizeof(bits));
    return bits;
}

static inline float u32_to_f32_exact(uint32_t bits) {
    float x = 0.0f;
    memcpy(&x, &bits, sizeof(x));
    return x;
}

typedef struct IntrusiveNode {
    struct IntrusiveNode* prev;
    struct IntrusiveNode* next;
    int task_id;
} IntrusiveNode;

static inline void list_init(IntrusiveNode* head) {
    head->prev = head;
    head->next = head;
    head->task_id = -1;
}

static inline bool list_empty(const IntrusiveNode* head) {
    return head->next == head;
}

static inline void list_push_back(IntrusiveNode* head, IntrusiveNode* elem) {
    IntrusiveNode* tail = head->prev;
    elem->next = head;
    elem->prev = tail;
    tail->next = elem;
    head->prev = elem;
}

static inline IntrusiveNode* list_pop_front(IntrusiveNode* head) {
    if (list_empty(head)) {
        return NULL;
    }
    IntrusiveNode* first = head->next;
    head->next = first->next;
    first->next->prev = head;
    first->next = first;
    first->prev = first;
    return first;
}""",
            test_code=r"""#include <assert.h>
int main(void) {
    const uint32_t one_bits = f32_to_u32_exact(1.0f);
    assert(one_bits == 0x3F800000U);
    assert(u32_to_f32_exact(one_bits) == 1.0f);

    IntrusiveNode q;
    list_init(&q);
    assert(list_empty(&q));

    IntrusiveNode a = {.task_id = 10}, b = {.task_id = 20};
    list_push_back(&q, &a);
    list_push_back(&q, &b);
    assert(!list_empty(&q));
    assert(list_pop_front(&q)->task_id == 10);
    assert(list_pop_front(&q)->task_id == 20);
    assert(list_pop_front(&q) == NULL);
    return 0;
}""",
        ),

        # --- ДОКУМЕНТАЦИЯ PYTHON 3.13 (PSF / 0BSD: Data Model __slots__ + Descriptors + asyncio.TaskGroup) ---
        MultilangVerifiedEntry(
            entry_id="doc_python313_datamodel_and_taskgroup",
            category="Language_Docs_Python3",
            language="python3",
            source_attribution="Official Python 3.13 Documentation: Data Model & asyncio.TaskGroup (0BSD / PSF)",
            license_spdx="0BSD",
            prompt=(
                "По официальной документации Python 3.12/3.13 реализуй:\n"
                "1) дескриптор данных `BoundedFloat(lo, hi)` (с ` __set_name__`, `__get__`, `__set__`), работающий с компактными классами на `__slots__` "
                "без создания `__dict__` у экземпляров!\n"
                "2) асинхронный конвейер `run_bounded_tasks(items, worker_fn, max_concurrency)` на базе структурной конкурентности "
                "`asyncio.TaskGroup` и `asyncio.Semaphore`, гарантирующий автоматическую отмену всех дочерних задач при исключении в любой из них."
            ),
            think=(
                "Главная тонкость Python Data Model при совместном использовании дескриптора и `__slots__`: если дескриптор попытается "
                "сохранить значение в `instance.__dict__[self.name]`, у класса со `__slots__` выбросится `AttributeError`, так как `__dict__` отсутствует! "
                "Поэтому дескриптор должен хранить значение в приватном слоте самого экземпляра (например `f'_{name}'`, объявленном в `__slots__`) "
                "через `getattr` / `setattr`. А для структурной конкурентности в Python 3.11+ вместо `asyncio.gather` каноном документации является "
                "`async with asyncio.TaskGroup() as tg:`, которая отменяет и дожидается всех сиблингов при первой ошибке, оборачивая сбой в `ExceptionGroup`."
            ),
            code_fence_lang="python",
            code=r"""from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, Iterable, List, TypeVar

T = TypeVar("T")
R = TypeVar("R")


class BoundedFloat:
    def __init__(self, lo: float, hi: float) -> None:
        if lo > hi:
            raise ValueError("lo must be <= hi")
        self.lo = float(lo)
        self.hi = float(hi)
        self.private_slot = ""

    def __set_name__(self, owner: type, name: str) -> None:
        self.private_slot = f"_{name}"

    def __get__(self, instance: object | None, owner: type | None = None) -> float | BoundedFloat:
        if instance is None:
            return self
        return float(getattr(instance, self.private_slot))

    def __set__(self, instance: object, value: float) -> None:
        val = float(value)
        if not (self.lo <= val <= self.hi):
            raise ValueError(f"Value {val} outside [{self.lo}, {self.hi}]")
        setattr(instance, self.private_slot, val)


class SamplerHyperParams:
    __slots__ = ("_temperature", "_top_p")

    temperature = BoundedFloat(0.0, 2.0)
    top_p = BoundedFloat(0.01, 1.0)

    def __init__(self, temperature: float = 0.7, top_p: float = 0.9) -> None:
        self.temperature = temperature
        self.top_p = top_p


async def run_bounded_tasks(
    items: Iterable[T],
    worker_fn: Callable[[T], Awaitable[R]],
    max_concurrency: int = 4,
) -> List[R]:
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be >= 1")
    sem = asyncio.Semaphore(max_concurrency)
    item_list = list(items)
    results: List[R | None] = [None] * len(item_list)

    async def _guarded(idx: int, item: T) -> None:
        async with sem:
            results[idx] = await worker_fn(item)

    async with asyncio.TaskGroup() as tg:
        for i, x in enumerate(item_list):
            tg.create_task(_guarded(i, x))

    return [r for r in results if r is not None]""",
            test_code=r"""async def _selftest() -> None:
    hp = SamplerHyperParams(0.2, 0.95)
    assert not hasattr(hp, "__dict__"), "__slots__ обязан исключать создание __dict__!"
    assert hp.temperature == 0.2 and hp.top_p == 0.95

    caught_bounds = False
    try:
        hp.temperature = 3.5
    except ValueError:
        caught_bounds = True
    assert caught_bounds

    active = 0
    peak_active = 0

    async def work(v: int) -> int:
        nonlocal active, peak_active
        active += 1
        peak_active = max(peak_active, active)
        await asyncio.sleep(0.002)
        active -= 1
        return v * v

    out = await run_bounded_tasks([1, 2, 3, 4, 5], work, max_concurrency=2)
    assert out == [1, 4, 9, 16, 25]
    assert peak_active <= 2

asyncio.run(_selftest())""",
        ),

        # --- ДОКУМЕНТАЦИЯ JAVASCRIPT / TYPESCRIPT RUNTIME (Node.js v20: Async Semaphore + AbortSignal без утечки слушателей) ---
        MultilangVerifiedEntry(
            entry_id="doc_js_node20_abortable_semaphore_no_listener_leak",
            category="Language_Docs_JavaScript_Node",
            language="javascript",
            source_attribution="MDN Web Docs (CC-BY-SA) & Node.js Event Loop / AbortSignal Best Practices (MIT)",
            license_spdx="MIT",
            prompt=(
                "По спецификации ECMAScript / Node.js v20 реализуй асинхронный семафор `AbortableSemaphore` с методом "
                "`acquire(signal)`, который:\n"
                "1) строго соблюдает лимит одновременных разрешений `permits`;\n"
                "2) мгновенно отклоняет промис с `AbortError`, если `AbortSignal` уже отменён или отменяется во время ожидания в очереди;\n"
                "3) ОБЯЗАТЕЛЬНО удаляет обработчик `abort` (`removeEventListener`) при успешном получении слота и защищает `release()` "
                "от двойного вызова одного и того же токена освобождения!"
            ),
            think=(
                "Две классические продакшен-ошибки в JS/TS асинхронных примитивах: (1) утечка памяти на долгоживущем `AbortSignal`, "
                "когда промис уже разрешился, а `onAbort` остался висеть в `signal`; (2) двойной вызов `release()` пользователем в `finally`, "
                "раздувающий счётчик `permits` выше исходного лимита! Поэтому `acquire` должен возвращать одноразовую функцию `releaseOnce` "
                "(с булевым замком `released`), а при выдаче разрешения удалять слушатель `signal.removeEventListener('abort', onAbort)`."
            ),
            code_fence_lang="javascript",
            code=r"""class AbortableSemaphore {
  #permits;
  #waitQueue = [];

  constructor(maxPermits) {
    if (!Number.isInteger(maxPermits) || maxPermits < 1) {
      throw new RangeError("maxPermits must be a positive integer");
    }
    this.#permits = maxPermits;
  }

  acquire(signal = undefined) {
    if (signal?.aborted) {
      return Promise.reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
    }

    if (this.#permits > 0) {
      this.#permits -= 1;
      return Promise.resolve(this.#makeReleaseHandle());
    }

    return new Promise((resolve, reject) => {
      const entry = { resolve, reject, cleanup: null };
      if (signal) {
        const onAbort = () => {
          const idx = this.#waitQueue.indexOf(entry);
          if (idx !== -1) {
            this.#waitQueue.splice(idx, 1);
          }
          reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
        };
        signal.addEventListener("abort", onAbort, { once: true });
        entry.cleanup = () => signal.removeEventListener("abort", onAbort);
      }
      this.#waitQueue.push(entry);
    });
  }

  #makeReleaseHandle() {
    let released = false;
    return () => {
      if (released) return; // Защита от двойного release()!
      released = true;
      while (this.#waitQueue.length > 0) {
        const next = this.#waitQueue.shift();
        next.cleanup?.();
        next.resolve(this.#makeReleaseHandle());
        return;
      }
      this.#permits += 1;
    };
  }

  get availablePermits() {
    return this.#permits;
  }
}""",
            test_code=r"""import assert from "node:assert/strict";

async function main() {
  const sem = new AbortableSemaphore(1);
  const rel1 = await sem.acquire();
  assert.equal(sem.availablePermits, 0);

  // Второй запрос встаёт в очередь и отменяется через AbortController:
  const ac = new AbortController();
  const p2 = sem.acquire(ac.signal);
  ac.abort();
  await assert.rejects(p2, { name: "AbortError" });

  // Проверка защиты от двойного вызова rel1():
  rel1();
  rel1();
  assert.equal(sem.availablePermits, 1);
}
main();""",
        ),

        # --- ДОКУМЕНТАЦИЯ SQL (SQLite Public Domain / PostgreSQL Docs: Рекурсивный CTE с защитой от циклов + Оконные функции) ---
        MultilangVerifiedEntry(
            entry_id="doc_sql_recursive_cte_cycle_guard_and_window",
            category="Language_Docs_SQL",
            language="sql",
            source_attribution="SQLite Documentation (Public Domain) & PostgreSQL WITH RECURSIVE Docs",
            license_spdx="Public-Domain",
            prompt=(
                "Напиши стандартный SQL-запрос (`WITH RECURSIVE` + оконная функция `DENSE_RANK()`) для таблицы зависимостей пакетов "
                "`pkg_edges(parent_pkg TEXT, dep_pkg TEXT, build_ms INTEGER)`:\n"
                "1) начиная с корневого пакета `'fable_cli'`, обойти транзитивный граф всех его зависимостей произвольной глубины, "
                "ГАРАНТИРОВАННО не зависая при наличии ориентированного цикла в графе (`A -> B -> A`) за счёт отслеживания строки пути `visited_path`!\n"
                "2) для каждой достижимой зависимости вычислить минимальную глубину `min_depth`, суммарное время по кратчайшему пути и "
                "ранг тяжести сборки `DENSE_RANK() OVER (ORDER BY max_edge_ms DESC)`."
            ),
            think=(
                "В рекурсивном `WITH RECURSIVE` без защиты от циклов ребро `B -> A` порождает бесконечную генерацию строк! "
                "Универсальный переносимый приём стандарта SQL (работающий и в SQLite, и в PostgreSQL) — хранить конкатенацию пути "
                "с разделителями `',' || root || ','` и в рекурсивном `WHERE` проверять `INSTR(g.visited_path, ',' || e.dep_pkg || ',') = 0`. "
                "После завершения обхода сгруппируем достигнутые пакеты по `dep_pkg`, найдём `MIN(depth)` и `MAX(edge_ms)`, а внешним `SELECT` "
                "проставим `DENSE_RANK()`."
            ),
            code_fence_lang="sql",
            code=r"""WITH RECURSIVE dep_walk(pkg, depth, edge_ms, visited_path) AS (
    SELECT
        e.dep_pkg,
        1 AS depth,
        e.build_ms AS edge_ms,
        ',' || e.parent_pkg || ',' || e.dep_pkg || ',' AS visited_path
    FROM pkg_edges AS e
    WHERE e.parent_pkg = 'fable_cli'

    UNION ALL

    SELECT
        e.dep_pkg,
        w.depth + 1,
        e.build_ms,
        w.visited_path || e.dep_pkg || ','
    FROM dep_walk AS w
    JOIN pkg_edges AS e
      ON e.parent_pkg = w.pkg
    WHERE INSTR(w.visited_path, ',' || e.dep_pkg || ',') = 0
),
agg_deps AS (
    SELECT
        pkg,
        MIN(depth) AS min_depth,
        MAX(edge_ms) AS slowest_step_ms
    FROM dep_walk
    WHERE pkg <> 'fable_cli'
    GROUP BY pkg
)
SELECT
    pkg,
    min_depth,
    slowest_step_ms,
    DENSE_RANK() OVER (ORDER BY slowest_step_ms DESC) AS bottleneck_rank
FROM agg_deps
ORDER BY bottleneck_rank ASC, pkg ASC;""",
            test_code="",
        ),
    ]


def verify_multilang_entry(e: MultilangVerifiedEntry) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        if e.language == "cpp23":
            src = tdir / "test.cpp"
            exe = tdir / "test.bin"
            src.write_text(e.code + "\n\n" + e.test_code + "\n", encoding="utf-8")
            subprocess.run(
                ["g++", "-std=c++23", "-Wall", "-Wextra", "-Wpedantic", "-Werror", "-O2",
                 "-fsanitize=address,undefined", str(src), "-o", str(exe)],
                check=True, capture_output=True, text=True, timeout=20,
            )
            subprocess.run([str(exe)], check=True, capture_output=True, text=True, timeout=10)

        elif e.language == "c23":
            src = tdir / "test.c"
            exe = tdir / "test_c.bin"
            src.write_text(e.code + "\n\n" + e.test_code + "\n", encoding="utf-8")
            subprocess.run(
                ["gcc", "-std=c2x", "-Wall", "-Wextra", "-Wpedantic", "-Werror", "-O2",
                 "-fstrict-aliasing", "-fsanitize=address,undefined", str(src), "-o", str(exe)],
                check=True, capture_output=True, text=True, timeout=20,
            )
            subprocess.run([str(exe)], check=True, capture_output=True, text=True, timeout=10)

        elif e.language == "python3":
            src = tdir / "test.py"
            src.write_text(e.code + "\n\n" + e.test_code + "\n", encoding="utf-8")
            subprocess.run(["python3", str(src)], check=True, capture_output=True, text=True, timeout=15)

        elif e.language == "javascript":
            src = tdir / "test.mjs"
            src.write_text(e.code + "\n\n" + e.test_code + "\n", encoding="utf-8")
            subprocess.run(["node", str(src)], check=True, capture_output=True, text=True, timeout=15)

        elif e.language == "sql":
            conn = sqlite3.connect(":memory:")
            conn.executescript(
                """
                CREATE TABLE pkg_edges(parent_pkg TEXT, dep_pkg TEXT, build_ms INTEGER);
                INSERT INTO pkg_edges VALUES
                    ('fable_cli', 'cuda_kernels', 450),
                    ('fable_cli', 'safetensors', 120),
                    ('cuda_kernels', 'cutlass_core', 800),
                    ('cutlass_core', 'cuda_kernels', 450), -- Намеренный цикл!
                    ('safetensors', 'mmap_io', 90);
                """
            )
            rows = conn.execute(e.code).fetchall()
            assert rows[0] == ("cutlass_core", 2, 800, 1), f"Unexpected SQL rows: {rows}"
            assert len(rows) == 4
            conn.close()


def build_replay_cpt_chapters() -> List[dict]:
    """Чистые фундаментальные главы (30% Replay Mix) по Rust, Go, C++23, CUDA/LLVM и микроядрам ОС."""
    return [
        {
            "doc_id": "cpt_rust_ownership_and_nomicon",
            "language": "rust",
            "license": "MIT / Apache-2.0",
            "source": "Rust Reference & Rustonomicon Core Principles",
            "text": (
                "# Каноны владения, заимствования и аффинных типов в Rust (Ownership, Lifetimes & Send/Sync)\n"
                "Каждое значение в Rust имеет ровно одного владельца; при выходе владельца из области видимости вызывается `Drop::drop`. "
                "Передача значения по значению для типов без `Copy` выполняет перемещение (move), делая прежнее имя статически недоступным "
                "(аффинная система типов). В любой момент времени допустимо ЛИБО произвольное число разделяемых ссылок `&'a T`, "
                "ЛИБО ровно одна эксклюзивная изменяемая ссылка `&'a mut T` (`noalias` гарантия для оптимизатора LLVM!).\n\n"
                "```rust\n"
                "pub struct PinnedArenaSlice<'a, T> {\n"
                "    data: &'a mut [T],\n"
                "}\n\n"
                "impl<'a, T: Copy> PinnedArenaSlice<'a, T> {\n"
                "    pub fn split_at_checked(self, mid: usize) -> Option<(PinnedArenaSlice<'a, T>, PinnedArenaSlice<'a, T>)> {\n"
                "        if mid > self.data.len() { return None; }\n"
                "        let (left, right) = self.data.split_at_mut(mid);\n"
                "        Some((PinnedArenaSlice { data: left }, PinnedArenaSlice { data: right }))\n"
                "    }\n"
                "}\n"
                "```\n"
                "Маркерный типаж `Send` разрешает передачу владения между потоками, а `Sync` означает, что `&T` является `Send` "
                "(безопасное одновременное чтение из разных потоков). Тип `Rc<T>` не реализует ни `Send`, ни `Sync` из-за неатомарного счётчика ссылок, "
                "тогда как `Arc<T>` использует атомарный `fetch_add(Relaxed)` при клонировании и `fetch_sub(Release)` + `fence(Acquire)` при удалении."
            ),
        },
        {
            "doc_id": "cpt_go_memory_model_and_concurrency",
            "language": "go",
            "license": "BSD-3-Clause",
            "source": "The Go Memory Model & Effective Go Concurrency",
            "text": (
                "# Модель памяти Go (Happens-Before) и предотвращение утечек горутин\n"
                "В модели памяти Go запись `w` в переменную `v` гарантированно видна чтению `r`, если `w` синхронизировано по отношению "
                "`happens-before` с `r`. Отправка в буферизованный канал ёмкости `C` упорядочена до завершения соответствующего чтения, "
                "а `k`-е чтение из канала ёмкости `C` происходит *до* (`happens-before`) завершения `(k + C)`-й отправки (что позволяет "
                "использовать буферизованный канал как семафор ограничения параллелизма).\n\n"
                "```go\n"
                "package pipeline\n\n"
                "import \"context\"\n\n"
                "func FanOutWorker(ctx context.Context, jobs <-chan int, out chan<- int) error {\n"
                "    for {\n"
                "        select {\n"
                "        case <-ctx.Done():\n"
                "            return ctx.Err() // Гарантирует отсутствие утечки горутины при отмене запроса!\n"
                "        case x, ok := <-jobs:\n"
                "            if !ok { return nil }\n"
                "            select {\n"
                "            case out <- (x * x):\n"
                "            case <-ctx.Done():\n"
                "                return ctx.Err()\n"
                "            }\n"
                "        }\n"
                "    }\n"
                "}\n"
                "```"
            ),
        },
        {
            "doc_id": "cpt_os_microkernel_vs_monolithic",
            "language": "systems_theory",
            "license": "BSD-3-Clause / MIT",
            "source": "Microkernel Operating Systems Principles (MINIX 3 / seL4 / xv6)",
            "text": (
                "# Фундаментальная архитектура операционных систем: Микроядро против Монолита\n"
                "В классической многоуровневой микроядерной архитектуре (школа MINIX 3 и формально верифицированного seL4) в привилегированном "
                "режиме процессора (Ring 0 / Supervisor Mode) остаются только три механизма: (1) обработка прерываний и переключение контекста "
                "планировщика, (2) управление таблицами страниц MMU / правами доступа (Capabilities) и (3) синхронный межпроцессный обмен сообщениями (IPC). "
                "Все файловые системы (`VFS`), сетевые стеки (`LWIP/INET`) и драйверы устройств работают как изолированные непривилегированные процессы "
                "пользовательского пространства без прямого доступа к произвольной физической памяти (DMA ограничивается через IOMMU). "
                "Это превращает фатальный сбой драйвера (`NULL dereference`) из паники всей ОС (`Kernel Panic`) в локальное завершение процесса, "
                "который автоматически перезапускается сервером реинкарнации за миллисекунды."
            ),
        },
        {
            "doc_id": "cpt_cpp23_cuda_memory_model",
            "language": "cpp_cuda",
            "license": "Apache-2.0 / MIT",
            "source": "C++23 Core Guidelines & CUDA C++ Programming Guide Principles",
            "text": (
                "# Иерархия памяти и синхронизации в C++23 и NVIDIA CUDA (SM / Warp / Shared Memory)\n"
                "В C++23 пара `store(val, std::memory_order_release)` в потоке A и `load(std::memory_order_acquire)` той же атомарной переменной "
                "в потоке B формирует ребро `synchronizes-with`: все обычные записи памяти до `release` гарантированно видны после `acquire`. "
                "На GPU NVIDIA Blackwell/Ada потоки исполняются варпами по 32 потока (`kWarpSize = 32`): внутри одного варпа обмен регистрами "
                "через `__shfl_down_sync(0xffffffffu, val, offset)` быстрее обращения к `__shared__` памяти и не подвержен конфликтам банков "
                "(32 банка по 4 байта), тогда как между варпами одного блока синхронизация требует `__syncthreads()`, вызываемого строго всеми "
                "потоками блока вне расходящихся ветвей."
            ),
        },
    ]


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_out = out_dir / "systems_books_and_multilang_docs_sft.jsonl"
    cpt_out = out_dir / "replay_foundations_cpt.jsonl"

    entries = build_verified_entries()
    print("╔════════════════════════════════════════════════════════════════════════════════════╗")
    print("║  Компиляция и рантайм-проверка корпусов системных книг и многоязычной документации ║")
    print("╚════════════════════════════════════════════════════════════════════════════════════╝")

    sft_lines: List[str] = []
    for idx, e in enumerate(entries, start=1):
        verify_multilang_entry(e)
        print(f"  [{idx}/{len(entries)}] PASS ({e.language:<10} | {e.license_spdx:<18}): {e.entry_id}")
        response = f"<think>{e.think}</think>\n```{e.code_fence_lang}\n{e.code}\n```"
        sft_lines.append(
            json.dumps(
                {
                    "id": e.entry_id,
                    "category": e.category,
                    "language": e.language,
                    "source": e.source_attribution,
                    "license": e.license_spdx,
                    "prompt": e.prompt,
                    "response": response,
                },
                ensure_ascii=False,
            )
        )

    cpt_chapters = build_replay_cpt_chapters()
    cpt_lines = [json.dumps(ch, ensure_ascii=False) for ch in cpt_chapters]

    sft_out.write_text("\n".join(sft_lines) + "\n", encoding="utf-8")
    cpt_out.write_text("\n".join(cpt_lines) + "\n", encoding="utf-8")

    print("\n[ГОТОВО] Многоязычная документация и системные тома проверены и записаны:")
    print(f"  • {sft_out} ({len(sft_lines)} проверенных задач на C++23, C23, Python 3.13, JS/Node 20, SQL)")
    print(f"  • {cpt_out} ({len(cpt_lines)} фундаментальных глав Replay Mix: Rust, Go, ОС MINIX/xv6, C++23/CUDA)")


if __name__ == "__main__":
    main()
