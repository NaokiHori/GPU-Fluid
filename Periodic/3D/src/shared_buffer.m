#include <stdlib.h>
#include <string.h>
#include "shared_buffer.h"

id<MTLBuffer> create_shared_buffer_or_die(
    id<MTLDevice> device,
    const size_t size
) {
  id<MTLBuffer> buffer = nil;
  if (0 != size) {
    buffer = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
  }
  if (nil == buffer) {
    NSLog(
        @"[Buffer Error] failed to allocate %lu bytes (max buffer length: %lu bytes)",
        (unsigned long)size,
        (unsigned long)[device maxBufferLength]
    );
    exit(EXIT_FAILURE);
  }
  memset([buffer contents], 0, size);
  return buffer;
}

