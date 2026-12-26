/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "worker_context.hpp"

namespace gl {
thread_local int WorkerContext::demandBuiltReadLimit_ = -1;
thread_local int WorkerContext::burstStartDemandBuiltCount_ = -1;
thread_local bool WorkerContext::phase2Finalize_ = false;
thread_local bool WorkerContext::inParallelWorkerPhase_ = false;
thread_local int WorkerContext::coreId_ = -1;
thread_local const void* WorkerContext::seedTaskFirst_ = nullptr;
thread_local const void* WorkerContext::seedTaskSecond_ = nullptr;
} // namespace gl
