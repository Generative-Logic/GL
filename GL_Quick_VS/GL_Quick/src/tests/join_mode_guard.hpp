/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/

#pragma once
#include "../infra/join_mode.hpp"

namespace gl { namespace tests {

    // Runs the enclosed code as a batch that runs the join engine: the
    // fixture's parameter load set the switch from its own configuration, so
    // the guard is constructed after the fixture and turns the switch off
    // again before the fixture is destroyed.
    struct JoinModeOn {
        JoinModeOn() { gl::join_mode::setEnabled(true); }
        ~JoinModeOn() { gl::join_mode::setEnabled(false); }
        JoinModeOn(const JoinModeOn&) = delete;
        JoinModeOn& operator=(const JoinModeOn&) = delete;
    };

}} // namespace gl::tests
