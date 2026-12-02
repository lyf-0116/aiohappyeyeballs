"""Base implementation."""

import asyncio
import functools
import itertools
import socket
from collections import defaultdict
from collections.abc import Sequence

from . import _staggered
from .types import AddrInfoType, SocketFactoryType


async def start_connection(
    addr_infos: Sequence[AddrInfoType],
    *,
    local_addr_infos: Sequence[AddrInfoType] | None = None,
    happy_eyeballs_delay: float | None = None,
    interleave: int | None = None,
    loop: asyncio.AbstractEventLoop | None = None,
    socket_factory: SocketFactoryType | None = None,
) -> socket.socket:
    """
    Connect to a TCP server.

    Create a socket connection to a specified destination.  The
    destination is specified as a list of AddrInfoType tuples as
    returned from getaddrinfo().

    The arguments are, in order:

    * ``family``: the address family, e.g. ``socket.AF_INET`` or
        ``socket.AF_INET6``.
    * ``type``: the socket type, e.g. ``socket.SOCK_STREAM`` or
        ``socket.SOCK_DGRAM``.
    * ``proto``: the protocol, e.g. ``socket.IPPROTO_TCP`` or
        ``socket.IPPROTO_UDP``.
    * ``canonname``: the canonical name of the address, e.g.
        ``"www.python.org"``.
    * ``sockaddr``: the socket address

    This method is a coroutine which will try to establish the connection
    in the background. When successful, the coroutine returns a
    socket.

    The expected use case is to use this method in conjunction with
    loop.create_connection() to establish a connection to a server::

            socket = await start_connection(addr_infos)
            transport, protocol = await loop.create_connection(
                MyProtocol, sock=socket, ...)
    """
    if not addr_infos:
        raise ValueError("addr_infos must not be empty")

    current_loop = loop or asyncio.get_running_loop()

    single_addr_info = len(addr_infos) == 1

    if happy_eyeballs_delay is not None and interleave is None:
        # If using happy eyeballs, default to interleave addresses by family
        interleave = 1

    if interleave and not single_addr_info:
        addr_infos = _interleave_addrinfos(addr_infos, interleave)

    # One sub-list per attempted address, appended by _connect_sock when the
    # attempt starts. In the race path the slots are filled out of order as
    # attempts finish, so the ledgers are only folded together once every
    # attempt has reached a verdict (see _merge_exceptions).
    # uvloop can raise RuntimeError instead of OSError.
    exceptions: list[list[OSError | RuntimeError]] = []
    # Every socket an attempt creates is registered here and stays owned by
    # that attempt until a verdict is returned. _close_open_sockets is the
    # single place that closes them, so a socket is never closed twice.
    open_sockets: list[socket.socket] = []
    sock: socket.socket | None = None
    if happy_eyeballs_delay is None or single_addr_info:
        # not using happy eyeballs
        for addrinfo in addr_infos:
            try:
                sock = await _connect_sock(
                    current_loop,
                    exceptions,
                    open_sockets,
                    addrinfo,
                    local_addr_infos,
                    socket_factory,
                )
            except (RuntimeError, OSError):
                sock = None
            finally:
                # Close every attempt's socket except the winner. Running in
                # finally also covers cancellation, and the same routine is
                # used by the happy eyeballs branch.
                _close_open_sockets(open_sockets, sock, exceptions)
            if sock is not None:
                break
    else:  # using happy eyeballs
        try:
            (
                winner_sock,
                _winner_index,
                _staggered_exceptions,
                _,
            ) = await _staggered.staggered_race(
                (
                    functools.partial(
                        _connect_sock,
                        current_loop,
                        exceptions,
                        open_sockets,
                        addrinfo,
                        local_addr_infos,
                        socket_factory,
                    )
                    for addrinfo in addr_infos
                ),
                happy_eyeballs_delay,
            )
            sock = winner_sock
        finally:
            # On cancellation (or another BaseException) staggered_race
            # unwinds without returning, so close every socket the attempts
            # had opened. In the normal path the winner, if any, is preserved.
            _close_open_sockets(open_sockets, sock)

    if sock is None:
        # All attempts have reached a verdict by now, so the per-attempt
        # sub-lists can safely be folded into one ledger. Cancelled attempts
        # never recorded anything, so no CancelledError leaks in here.
        all_exceptions = _merge_exceptions(exceptions)
        try:
            first_exception = all_exceptions[0]
            if len(all_exceptions) == 1:
                raise first_exception
            else:
                # If they all have the same str(), raise one.
                model = str(first_exception)
                if all(str(exc) == model for exc in all_exceptions):
                    raise first_exception
                # Raise a combined exception so the user can see all
                # the various error messages.
                msg = "Multiple exceptions: {}".format(
                    ", ".join(str(exc) for exc in all_exceptions)
                )
                # If the errno is the same for all exceptions, raise
                # an OSError with that errno.
                if isinstance(first_exception, OSError):
                    first_errno = first_exception.errno
                    if all(
                        isinstance(exc, OSError) and exc.errno == first_errno
                        for exc in all_exceptions
                    ):
                        raise OSError(first_errno, msg)
                elif isinstance(first_exception, RuntimeError) and all(
                    isinstance(exc, RuntimeError) for exc in all_exceptions
                ):
                    raise RuntimeError(msg)
                # We have a mix of OSError and RuntimeError
                # so we have to pick which one to raise.
                # and we raise OSError for compatibility
                raise OSError(msg)
        finally:
            all_exceptions = None  # type: ignore[assignment]
            exceptions = None  # type: ignore[assignment]

    return sock


async def _connect_sock(
    loop: asyncio.AbstractEventLoop,
    exceptions: list[list[OSError | RuntimeError]],
    open_sockets: list[socket.socket],
    addr_info: AddrInfoType,
    local_addr_infos: Sequence[AddrInfoType] | None = None,
    socket_factory: SocketFactoryType | None = None,
) -> socket.socket:
    """
    Create, bind and connect one socket.

    Every socket created here is registered in ``open_sockets`` and stays
    owned by this attempt until the caller runs ``_close_open_sockets``. On
    success the open socket is returned and ownership passes to the caller;
    on failure the exception is recorded and re-raised, while the socket is
    left open in ``open_sockets`` instead of being closed here. Centralizing
    the close in one place keeps ownership unambiguous and prevents both
    leaks and double closes when several staggered attempts finish at once.
    """
    my_exceptions: list[OSError | RuntimeError] = []
    exceptions.append(my_exceptions)
    family, type_, proto, _, address = addr_info
    sock: socket.socket | None = None
    try:
        if socket_factory is not None:
            sock = socket_factory(addr_info)
        else:
            sock = socket.socket(family=family, type=type_, proto=proto)
        open_sockets.append(sock)
        sock.setblocking(False)
        if local_addr_infos is not None:
            for lfamily, _, _, _, laddr in local_addr_infos:
                # skip local addresses of different family
                if lfamily != family:
                    continue
                try:
                    sock.bind(laddr)
                    break
                except OSError as exc:
                    msg = (
                        f"error while attempting to bind on "
                        f"address {laddr!r}: "
                        f"{(exc.strerror or '').lower()}"
                    )
                    exc = OSError(exc.errno, msg)
                    my_exceptions.append(exc)
            else:  # all bind attempts failed
                if my_exceptions:
                    raise my_exceptions.pop()
                else:
                    raise OSError(f"no matching local address with {family=} found")
        await loop.sock_connect(sock, address)
    except (RuntimeError, OSError) as exc:
        my_exceptions.append(exc)
        raise
    else:
        return sock


def _close_open_sockets(
    open_sockets: list[socket.socket],
    winner: socket.socket | None,
    exceptions: list[list[OSError | RuntimeError]] | None = None,
) -> None:
    """
    Close every registered socket except the winner, each exactly once.

    Closing is centralized here so the sequential and happy eyeballs branches
    share one cleanup path and an attempt never closes its own socket. When
    ``exceptions`` is given, an error raised while closing is recorded there
    and re-raised so callers still observe close failures.
    """
    close_error: OSError | None = None
    while open_sockets:
        sock = open_sockets.pop()
        if sock is winner:
            continue
        try:
            sock.close()
        except OSError as exc:
            if close_error is None:
                close_error = exc
    if close_error is not None:
        if exceptions is not None:
            exceptions.append([close_error])
        raise close_error


def _merge_exceptions(
    exceptions: list[list[OSError | RuntimeError]],
) -> list[OSError | RuntimeError]:
    """Flatten the per-attempt exception sub-lists into one ledger."""
    return [exc for sub in exceptions for exc in sub]


def _interleave_addrinfos(
    addrinfos: Sequence[AddrInfoType], first_address_family_count: int = 1
) -> list[AddrInfoType]:
    """Interleave list of addrinfo tuples by family."""
    # Group addresses by family
    addrinfos_by_family: defaultdict[int, list[AddrInfoType]] = defaultdict(list)
    for addr in addrinfos:
        addrinfos_by_family[addr[0]].append(addr)
    addrinfos_lists = list(addrinfos_by_family.values())

    reordered: list[AddrInfoType] = []
    if first_address_family_count > 1:
        reordered.extend(addrinfos_lists[0][: first_address_family_count - 1])
        del addrinfos_lists[0][: first_address_family_count - 1]
    reordered.extend(
        [
            a
            for a in itertools.chain.from_iterable(
                itertools.zip_longest(*addrinfos_lists)
            )
            if a is not None
        ]
    )
    return reordered
