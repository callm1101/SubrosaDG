#[[
# @file CMakeLists.txt
# @brief Incremental build configuration for SubrosaDG develop notes.
#
# @author Yufei.Liu, Calm.Liu@outlook.com | Chenyu.Bao, bcynuaa@163.com
# @date 2023-07-24
#
# @version 0.1.0
# @copyright Copyright (c) 2022 - 2026 by SubrosaDG developers. All rights reserved.
# SubrosaDG is free software and is distributed under the MIT license.
#]]

set(DEVELOP_NOTE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/docs/develop-note")
set(DEVELOP_NOTE_PDF "${DEVELOP_NOTE_OUTPUT_DIRECTORY}/develop-note.pdf")

file(GLOB DEVELOP_NOTE_SECTIONS CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_LIST_DIR}/sections/*.tex"
)
list(SORT DEVELOP_NOTE_SECTIONS)

file(MAKE_DIRECTORY "${DEVELOP_NOTE_OUTPUT_DIRECTORY}")

add_custom_command(
    OUTPUT "${DEVELOP_NOTE_PDF}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${DEVELOP_NOTE_OUTPUT_DIRECTORY}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_LIST_DIR}/develop-note.cls"
        "${DEVELOP_NOTE_OUTPUT_DIRECTORY}/develop-note.cls"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_LIST_DIR}/references.bib"
        "${DEVELOP_NOTE_OUTPUT_DIRECTORY}/references.bib"
    COMMAND ${CMAKE_COMMAND} -E remove_directory "${DEVELOP_NOTE_OUTPUT_DIRECTORY}/sections"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_LIST_DIR}/sections"
        "${DEVELOP_NOTE_OUTPUT_DIRECTORY}/sections"
    COMMAND ${XELATEX_COMPILER} ${LATEX_COMPILER_FLAGS}
        -output-directory "${DEVELOP_NOTE_OUTPUT_DIRECTORY}"
        "${CMAKE_CURRENT_LIST_DIR}/develop-note.tex"
    COMMAND ${BIBTEX_COMPILER} develop-note.aux
    COMMAND ${XELATEX_COMPILER} ${LATEX_COMPILER_FLAGS}
        -output-directory "${DEVELOP_NOTE_OUTPUT_DIRECTORY}"
        "${CMAKE_CURRENT_LIST_DIR}/develop-note.tex"
    COMMAND ${XELATEX_COMPILER} ${LATEX_COMPILER_FLAGS}
        -output-directory "${DEVELOP_NOTE_OUTPUT_DIRECTORY}"
        "${CMAKE_CURRENT_LIST_DIR}/develop-note.tex"
    DEPENDS
        "${CMAKE_CURRENT_LIST_DIR}/develop-note.tex"
        "${CMAKE_CURRENT_LIST_DIR}/develop-note.cls"
        "${CMAKE_CURRENT_LIST_DIR}/references.bib"
        ${DEVELOP_NOTE_SECTIONS}
    WORKING_DIRECTORY "${DEVELOP_NOTE_OUTPUT_DIRECTORY}"
    COMMENT "Building develop-note PDF with XeLaTeX"
    VERBATIM
)

add_custom_target(develop-note ALL
    DEPENDS "${DEVELOP_NOTE_PDF}"
)
