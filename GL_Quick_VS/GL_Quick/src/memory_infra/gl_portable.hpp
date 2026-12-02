/* Generative Logic : A deterministic reasoning and knowledge generation engine.
 Copyright(C) 2025-2026 Generative Logic UG(haftungsbeschränkt)

 Licensed under the Business Source License 1.1 — see the LICENSE file.
 Production use requires a commercial license — see https://generative-logic.com/license.
 Contributions require CLA — see CONTRIBUTING.md.*/


#pragma once

// Qualifier macros of the single hash-map format (D-635, `cold_map_format.hpp`).
//
// - GL_HD / GL_HD_CONSTEXPR: qualifier of a shared format function (`inline`,
//   `inline constexpr`).
// - GL_CONSTANT: a named compile-time constant.
// - GL_CPTR(T): a pointer to read-only memory.
// - GL_CHAR / GL_UCHAR: the byte types of key and blob bytes.
// - GL_CAST(T)(x) / GL_PTR_CAST(T)(x): a value / pointer conversion.

#define GL_HD inline
#define GL_HD_CONSTEXPR inline constexpr
#define GL_CONSTANT inline constexpr
#define GL_CPTR(T) const T*
#define GL_CHAR char
#define GL_UCHAR unsigned char
#define GL_CAST(T) static_cast<T>
#define GL_PTR_CAST(T) reinterpret_cast<T>
