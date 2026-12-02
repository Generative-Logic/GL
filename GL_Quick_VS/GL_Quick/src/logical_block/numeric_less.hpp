/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include "../memory.hpp"
#include "../memory_infra/temporary_witness_store.hpp"
namespace gl {
namespace tests { struct RuntimeSupportFixture; }







        // named functor comparator: compares numeric strings like Python's key=int
        struct NumericLess {
            bool operator()(const std::string& a, const std::string& b) const {
                return std::atoi(a.c_str()) < std::atoi(b.c_str());
            }
        };
}
