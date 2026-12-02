/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#pragma once
#include <map>
#include <string>
namespace gl {
/// @brief One owned syntax node carrying its free argument types.
/// @details Deleting the node recursively deletes its two child subtrees.
struct AnalysisNode {
    std::string value;
    AnalysisNode* left = nullptr;
    AnalysisNode* right = nullptr;
    std::map<std::string, std::string> remainingArgsDefs;
    /// @brief Construct an empty analysis node.
    /// @details Child pointers start null and argument metadata starts empty.
    /// @return Constructed node.
    AnalysisNode();
    /// @brief Destroy this node's owned child subtrees.
    /// @details Each child is deleted exactly once by its parent.
    /// @return None.
    ~AnalysisNode();
};
} // namespace gl
