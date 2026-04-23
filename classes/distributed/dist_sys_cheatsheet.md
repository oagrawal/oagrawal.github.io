# Distributed Systems Cheatsheet (Kleppmann Notes)

---

## 1.1 Introduction to Distributed Systems

No shared address space. Multiple devices communicate over network for one objective.

**Why distribute?**
- Inherently distributed apps (e.g. messaging across the world)
- Better reliability — survive node failures
- Better perf — locality; solve bigger problems

★ **Disadvantage:** networks go down, processes crash → need fault tolerance

---

## 1.2 Network Abstractions

Model: node i → message m → node j. Real nets use different physical media.

- **Latency** (seconds) & **Bandwidth** (bits/s) are the key properties
- Observe at message level (Charles) or packet level (Wireshark)

---

## 1.3 Remote Procedure Calls (RPC)

RPC = local function call that runs on a remote machine. Goal: **location transparency**.

**Flow**
- Client calls stub → stub marshals args into msg m1 → sent to server
- Server unmarshals → runs real fn → marshals result → sends m2 back
- Client stub unmarshals m2 → returns value as if local

★ Location transparency breaks with failures — remote calls can hang or silently lose results

**In practice**
- Client–server: browser fetching web page
- Microservices / SOA: large app split into services on many nodes
- IDL (Interface Def. Lang) = language-agnostic type signatures → stubs for any lang
- RPC enables interoperability across languages

---

## 2.1 Two Generals Problem

Two armies coordinate attack via messengers that may be captured. No guaranteed agreement over unreliable channel.

★ No 'common knowledge' possible over unreliable channel — can never be 100% sure both sides agreed

- Online shops work because credit-card charges are revocable (escape hatch), not because problem is solved

---

## 2.2 Byzantine Generals

n generals, up to f traitors. Traitors send contradictory messages. Messages reliable; senders may lie.

- Honest generals don't know who is a traitor; traitors know each other
- **Theorem:** need ≥ 3f + 1 generals total to tolerate f traitors

★ Cryptography (digital signatures) helps — traitor can't forge a signature

---

## 2.3 System Models

**Network**
- **Reliable** — always arrives, in order (not realistic)
- **Fair-loss** — may be lost, retry eventually gets through
- **Arbitrary** — loss, duplicates, reorder, corruption; partitions possible

**Node failure**
- **Crash-stop** — crashes, stays silent forever
- **Crash-recovery** — crashes but may restart; in-memory state lost
- **Byzantine** — any deviation from algorithm (hardest)

**Timing**
- **Synchronous** — known bounds on delay & processing
- **Partially synchronous** — bounds exist but unknown, or sync after GST
- **Asynchronous** — no timing guarantees

Note: Pure synchrony unrealistic. Most systems assume partial synchrony.

---

## 2.4 Fault Tolerance

- **Availability** = uptime = fraction of time service runs correctly
- **SLO** = availability goal; **SLA** = contract specifying SLO
- **Fault** = one component misbehaves; **Failure** = whole system broken

**Failure detectors**
- **Perfect FD** — never wrong. Only in synchronous systems
- **Via timeout** — can't distinguish: crashed / slow / lost msg / delayed
- **Eventually perfect FD** — may be wrong briefly, eventually correct. Works in partial sync

---

## 3.1 Physical Time & 3.2 Clock Sync

- **Physical clock** = counts real seconds (drifts without correction)
- **Logical clock** = counts events (not real seconds)
- **NTP** — periodic network sync; **PTP** — GPS-synced, higher precision
- **Monotone clock** — only moves forward; safe for elapsed time
- **Time-of-day clock** — can jump backward; not safe for intervals

---

## 3.3 / 4.1 Ordering & Logical Time

'Happens before' (→) lets us order events without perfect clocks.

**Lamport clocks**
- Increment counter L on every event
- Attach L to every message sent
- On receive: L = max(own L, received L) + 1
- If a→b then L(a) < L(b). Converse NOT guaranteed.

**Vector clocks**
- Each node keeps vector VC[n] (one entry per node)
- On send: increment own entry, attach whole vector
- On receive: element-wise max, then increment own entry
- VC(a) < VC(b) iff a causally happened before b — complete causal order

---

## 4.2 Broadcast Protocols

Broadcast = message to a group. Receiving ≠ delivering (hold until ordering satisfied).

**Hierarchy (weakest → strongest)**
- **Best-effort** — send, no retry on failure
- **Reliable** — correct nodes eventually deliver if sender correct
- **FIFO** — same-sender messages in send order
- **Causal** — if A→B causally, all nodes deliver A before B
- **Total order** — all nodes deliver all msgs in same order
- **FIFO-total order** — FIFO + total order. Strongest; used for SMR

---

## 4.3 Algorithms

- **Eager reliable broadcast** — rebroadcast on receipt → O(n²) msgs
- **Gossip** — forward to random subset. Probabilistic, efficient

---

## 5.1 Replication

Store same data on multiple nodes for availability & fault tolerance.

**Idempotence**
- f(f(x)) = f(x) — safe to retry. But f(g(f(x))) ≠ g(f(x)) in general

**Retry semantics**
- **At-most-once** — no retry (may lose op)
- **At-least-once** — retry until ACK (may apply twice)
- **Exactly-once** — retry + server deduplication (hardest)

**Concurrent writes**
- Timestamps + tombstones — deleted items leave tombstone
- **Last Writer Wins (LWW)** — highest timestamp survives
- **Multi-value register** — keep all versions, app resolves conflict

---

## 5.2 Quorums

Quorum = min nodes that must respond.

- **Write quorum W:** must write to ≥ W replicas
- **Read quorum R:** must read from ≥ R replicas
- R + W > N → overlap → read-after-write consistency
- **Read repair:** client finds stale data → writes fresh data back to stale replicas

---

## 5.3 State Machine Replication

Same initial state + same ops in same order → same state everywhere.

- Use FIFO-total order broadcast to deliver every update to all replicas
- **Leader-based:** single leader sequences & broadcasts writes to followers

**Weaker broadcast tradeoffs**
- Causal OK if concurrent updates commute + deterministic
- Reliable OK if all updates commute + deterministic
- Best-effort OK if also idempotent + tolerate message loss

---

## 6.1 Consensus

Several nodes agree on one value. Decision is permanent once made.

★ **Consensus ≡ total-order broadcast** (formally equivalent)

**Why not just single leader?**
- Easy for ordering, but leader crash requires consensus to safely pick new leader
- **Split-brain:** two nodes both think they're leader → data corruption

**Common algorithms**
- **Paxos** — single-value consensus
- **Multi-Paxos** — generalization to replicated log (TOB)
- **Raft** — same power as Multi-Paxos, designed for understandability
- **ZAB, Viewstamped Replication** — FIFO-TOB, used in ZooKeeper
- System model: crash-recovery + partial synchrony. Impossible in async (FLP)

---

## 6.2 Raft — Leader Election

**Node states**
- **Follower** — default; waits for heartbeats
- **Candidate** — didn't hear from leader, starts election
- **Leader** — elected; handles all writes, replicates log

**Election flow**
- Follower timeout → Candidate, increments term, requests votes
- Each node votes at most once per term
- Quorum of votes → Leader. Split vote → new election with higher term

★ **Invariant 1:** Same term# + same log index → logs identical up to that index

★ **Invariant 2:** Committed log entry never changed; uncommitted may be overwritten

- Each log entry = (msg, term). Multiple leaders OK only if from different terms

---

## 7.1 Two-Phase Commit (2PC)

Atomic commit across nodes: all commit or all abort. Any node can veto (unlike consensus).

**Protocol**
- **Phase 1 (Prepare):** coord sends Prepare(T) → each node votes Yes (locks) or No (aborts)
- **Phase 2 (Commit):** all Yes → Commit(T); any No → Abort(T)

★ **Blocking problem:** coordinator crash after Yes votes but before Commit → participants stuck holding locks

Note: Fault-tolerant 2PC via consensus is Kleppmann's own variant. 3PC / Tx Commit are different.

---

## 7.2 Linearizability

Operations behave as if executed atomically at single point in time on single copy of data.

- Every read sees the most recent write
- Quorum reads + writes alone do NOT guarantee linearizability

**ABD algorithm**
- After reading from quorum, write value back to quorum before returning ('read repair')
- This extra write step makes quorum ops linearizable
- Linearizable CAS in distributed system requires total-order broadcast

---

## 7.3 Eventual Consistency

Linearizability is costly. Eventual consistency trades guarantees for perf.

**Eventual consistency**
- All non-faulty replicas eventually deliver same updates (no time guarantee)

**Strong Eventual Consistency (SEC)**
- Eventual delivery + convergence: same updates → same state even if in different orders
- No coordination needed; uses causal broadcast or weaker
- Concurrent updates must have a merge rule

**CAP Theorem**
- Strongly consistent (linearizable) OR available during network partition — not both
- Choose availability → must eventually reconcile diverged state

---

## Summary: Consistency Models — what each problem needs

| Problem | Wait for | Synchrony |
|---|---|---|
| Atomic Commit | All participating nodes | Partial sync |
| Consensus / TOB / Lin. CAS | Quorum | Partial sync |
| Linearizable get/set | Quorum | Async |
| Eventual / Causal / FIFO | None (local state) | Async |
