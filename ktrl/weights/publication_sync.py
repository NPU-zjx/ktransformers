"""Sync and reclaim only complete written pages in a newly created model file."""
import os

from .publication_trace import publication_span


def merge_ranges(ranges):
    result = []
    for start, end in sorted(ranges):
        if start < 0 or end < start:
            raise ValueError('Invalid written interval')
        if start == end:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def subtract_ranges(ranges, removed):
    result = []
    removed = merge_ranges(removed)
    for start, end in merge_ranges(ranges):
        cursor = start
        for left, right in removed:
            if right <= cursor:
                continue
            if left >= end:
                break
            if left > cursor:
                result.append((cursor, min(left, end)))
            cursor = max(cursor, right)
            if cursor >= end:
                break
        if cursor < end:
            result.append((cursor, end))
    return result


class BoundedSync:
    def __init__(self, fd, threshold_bytes, reclaim=True, page_bytes=None):
        if type(threshold_bytes) is not int or threshold_bytes < 1:
            raise ValueError('Sync threshold must be a positive integer')
        self.fd, self.threshold_bytes, self.reclaim = fd, threshold_bytes, reclaim
        self.page_bytes = page_bytes or os.sysconf('SC_PAGE_SIZE')
        self.written, self.advised = [], []
        self.pending_bytes = 0
        self.synced_write_bytes = 0
        self.sync_calls = 0
        self.advice_calls = 0
        self.advised_bytes = 0

    def record_write(self, offset, length):
        if type(offset) is not int or type(length) is not int or offset < 0 or length < 0:
            raise ValueError('Invalid write offset or length')
        if not length:
            return
        end = offset + length
        self.written = merge_ranges(self.written + [(offset, end)])
        # Rewriting any byte makes the entire touched page dirty again.
        page = self.page_bytes
        dirty_pages = [(offset // page * page, (end + page - 1) // page * page)]
        self.advised = subtract_ranges(self.advised, dirty_pages)
        self.pending_bytes += length

    def maybe_sync(self):
        if self.pending_bytes >= self.threshold_bytes:
            self.sync()

    def _advise_complete_pages(self):
        if not self.reclaim:
            return
        page = self.page_bytes
        complete = merge_ranges([((start + page - 1) // page * page, end // page * page)
                                 for start, end in self.written
                                 if (start + page - 1) // page * page < end // page * page])
        for start, end in subtract_ranges(complete, self.advised):
            with publication_span('writer_fadvise', offset=start, bytes=end-start):
                os.posix_fadvise(self.fd, start, end-start, os.POSIX_FADV_DONTNEED)
            self.advice_calls += 1
            self.advised_bytes += end-start
            self.advised = merge_ranges(self.advised + [(start, end)])

    def sync(self):
        if not self.pending_bytes:
            return
        with publication_span('writer_fdatasync', pending_bytes=self.pending_bytes):
            os.fdatasync(self.fd)
        self.sync_calls += 1
        self.synced_write_bytes += self.pending_bytes
        self.pending_bytes = 0
        self._advise_complete_pages()

    def finish(self, total_bytes):
        if self.written != ([(0, total_bytes)] if total_bytes else []):
            raise RuntimeError('Refusing to publish model file with unwritten holes')
        with publication_span('writer_final_fsync', bytes=total_bytes):
            os.fsync(self.fd)
        self.sync_calls += 1
        self.synced_write_bytes += self.pending_bytes
        self.pending_bytes = 0
        self._advise_complete_pages()
        # Now the whole file, including its partial trailing page, is complete.
        if self.reclaim and total_bytes:
            with publication_span('writer_final_fadvise', bytes=total_bytes):
                os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)
            self.advice_calls += 1

    def stats(self):
        return dict(sync_calls=self.sync_calls, fadvise_calls=self.advice_calls,
                    synced_write_bytes=self.synced_write_bytes,
                    complete_page_bytes_advised=self.advised_bytes,
                    sync_threshold_bytes=self.threshold_bytes)
