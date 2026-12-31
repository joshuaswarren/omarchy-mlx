# Writes SPARSE_FORMAT(name) for each VkFormat that HEADER, a vulkan_core.h,
# defines with a number. That leaves out aliases. VK_FORMAT_UNDEFINED is not a
# format.
#
#   cmake -DHEADER=FILE -DOUTPUT=FILE -P sparse_format_names.cmake

file(STRINGS "${HEADER}" lines REGEX "^    VK_FORMAT_[A-Za-z0-9_]+ = [0-9]+,")
set(names "")
foreach(line IN LISTS lines)
  string(REGEX MATCH "VK_FORMAT_[A-Za-z0-9_]+" name "${line}")
  if(NOT name STREQUAL "VK_FORMAT_UNDEFINED")
    string(APPEND names "SPARSE_FORMAT(${name})\n")
  endif()
endforeach()
if(NOT names MATCHES "VK_FORMAT_R8_UINT\\)")
  message(FATAL_ERROR "No VkFormat list in ${HEADER}")
endif()
file(WRITE "${OUTPUT}" "${names}")
