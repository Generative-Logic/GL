/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/
#include "analysis_node.hpp"
namespace gl {
/// @brief Construct an empty analysis node.
/// @details Child pointers start null and argument metadata starts empty.
/// @return Constructed node.
AnalysisNode::AnalysisNode() {}
/// @brief Destroy this node's owned child subtrees.
/// @details Each child is deleted exactly once by its parent.
/// @return None.
AnalysisNode::~AnalysisNode() { delete left; delete right; }
} // namespace gl
