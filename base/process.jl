# This file is a part of Julia. License is MIT: https://julialang.org/license

mutable struct Process <: AbstractPipe
    cmd::Cmd
    handle::Ptr{Cvoid}
    in::IO
    out::IO
    err::IO
    syncd::Vector{Task}
    exitcode::Int64
    termsignal::Int32
    exitnotify::ThreadSynchronizer
    function Process(cmd::Cmd, handle::Ptr{Cvoid}, syncd::Vector{Task})
        this = new(cmd, handle, devnull, devnull, devnull, syncd,
                   typemin(fieldtype(Process, :exitcode)),
                   typemin(fieldtype(Process, :termsignal)),
                   ThreadSynchronizer())
        finalizer(uvfinalize, this)
        return this
    end
end
pipe_reader(p::Process) = p.out
pipe_writer(p::Process) = p.in

# Represents a whole pipeline of any number of related processes
# so the entire pipeline can be treated as one entity
mutable struct ProcessChain <: AbstractPipe
    processes::Vector{Process}
    in::IO
    out::IO
    err::IO
    function ProcessChain()
        return new(Process[], devnull, devnull, devnull)
    end
end
pipe_reader(p::ProcessChain) = p.out
pipe_writer(p::ProcessChain) = p.in

# A lightweight pair of a child OS_HANDLE and associated Task that will
# complete only after all content has been read from it for synchronizing
# state without the kernel to aid.
struct SyncCloseFD
    fd
    t::Task
end
rawhandle(io::SyncCloseFD) = rawhandle(io.fd)

# release ownership of the libuv handle
function uvfinalize(proc::Process)
    if proc.handle != C_NULL
        iolock_begin()
        if proc.handle != C_NULL
            disassociate_julia_struct(proc.handle)
            ccall(:jl_close_uv, Cvoid, (Ptr{Cvoid},), proc.handle)
            proc.handle = C_NULL
        end
        iolock_end()
    end
    nothing
end

# called when the process dies
function uv_return_spawn(p::Ptr{Cvoid}, exit_status::Int64, termsignal::Int32)
    data = ccall(:jl_uv_process_data, Ptr{Cvoid}, (Ptr{Cvoid},), p)
    data == C_NULL && return
    proc = unsafe_pointer_to_objref(data)::Process
    proc.exitcode = exit_status
    proc.termsignal = termsignal
    disassociate_julia_struct(proc.handle) # ensure that data field is set to C_NULL
    ccall(:jl_close_uv, Cvoid, (Ptr{Cvoid},), proc.handle)
    proc.handle = C_NULL
    lock(proc.exitnotify)
    try
        notify(proc.exitnotify)
    finally
        unlock(proc.exitnotify)
    end
    nothing
end

# called when the libuv handle is destroyed
function _uv_hook_close(proc::Process)
    Libc.free(@atomicswap :not_atomic proc.handle = C_NULL)
    nothing
end

const SpawnIO  = Union{IO, IOServer, RawFD, OS_HANDLE, SyncCloseFD} # internal copy of Redirectable, removing FileRedirect and adding SyncCloseFD
const SpawnIOs = Memory{SpawnIO} # convenience name for readability (used for dispatch also to clearly distinguish from Vector{Redirectable})

function as_cpumask(cpus::Vector{UInt16})
    n = max(Int(maximum(cpus)), Int(ccall(:uv_cpumask_size, Cint, ())))
    cpumask = zeros(Bool, n)
    for i in cpus
        cpumask[i] = true
    end
    return cpumask
end

# handle marshalling of `Cmd` arguments from Julia to C
@noinline function _spawn_primitive(file, cmd::Cmd, stdio::SpawnIOs,
                                    tok::MaybeToken=default_cancel_token())
    # Entry cancellation check before the child exists: a spawn under an
    # already-cancelled token must not run the command (its side effects
    # cannot be taken back). `tok` is the *resolved* token of the public
    # operation (run/open/success/read), threaded down here so an explicit
    # token - or an explicit `cancel = nothing` shield - governs the spawn
    # itself, not whatever the ambient scope happens to be.
    @cancel_check tok
    loop = eventloop()
    cpumask = cmd.cpus
    cpumask === nothing || (cpumask = as_cpumask(cpumask))
    GC.@preserve stdio begin
        iohandles = Tuple{Cint, UInt}[ # assuming little-endian layout
            let h = rawhandle(io)
                h === C_NULL     ? (0x00, UInt(0)) :
                h isa OS_HANDLE  ? (0x02, UInt(cconvert(@static(Sys.iswindows() ? Ptr{Cvoid} : Cint), h))) :
                h isa Ptr{Cvoid} ? (0x04, UInt(h)) :
                error("invalid spawn handle $h from $io")
            end
            for io in stdio]
        syncd = Task[io.t for io in stdio if io isa SyncCloseFD]
        handle = Libc.malloc(_sizeof_uv_process)
        disassociate_julia_struct(handle)
        (; exec, flags, env, dir, uid, gid) = cmd
        flags ⊻= UV_PROCESS_WINDOWS_DISABLE_EXACT_NAME # libuv inverts the default for this, so flip this bit now
        if uid !== nothing
            flags |= UV_PROCESS_SETUID
        end
        if gid !== nothing
            flags |= UV_PROCESS_SETGID
        end
        iolock_begin()
        err = ccall(:jl_spawn, Int32,
                  (Cstring, Ptr{Cstring}, Ptr{Cvoid}, Ptr{Cvoid},
                   Ptr{Tuple{Cint, UInt}}, Cint,
                   UInt32, Ptr{Cstring}, Cstring, Ptr{Bool}, Csize_t,
                   UInt32, UInt32, Ptr{Cvoid}),
            file, exec, loop, handle,
            iohandles, length(iohandles),
            flags,
            env === nothing ? C_NULL : env,
            isempty(dir) ? C_NULL : dir,
            cpumask === nothing ? C_NULL : cpumask,
            cpumask === nothing ? 0 : length(cpumask),
            uid === nothing ? typemax(UInt32) : uid,
            gid === nothing ? typemax(UInt32) : gid,
            @cfunction(uv_return_spawn, Cvoid, (Ptr{Cvoid}, Int64, Int32)))
        if err == 0
            pp = Process(cmd, handle, syncd)
            associate_julia_struct(handle, pp)
            iolock_end()
            return pp
        else
            ccall(:jl_forceclose_uv, Cvoid, (Ptr{Cvoid},), handle) # will call free on handle eventually
            iolock_end()
            throw(_UVError("could not spawn " * repr(cmd), err))
        end
    end
end

# The `tok::MaybeToken` threaded through the _spawn chain is the resolved
# token of the public operation; see _spawn_primitive.
_spawn(cmds::AbstractCmd, tok::MaybeToken=default_cancel_token()) =
    _spawn(cmds, SpawnIOs(), tok)

function _spawn(cmd::AbstractCmd, stdios::Vector{Redirectable},
                tok::MaybeToken=default_cancel_token())
    pp = setup_stdios(stdios) do stdios
        return _spawn(cmd, stdios, tok)
    end
    return pp
end

# optimization: we can spawn `Cmd` directly without allocating the ProcessChain
function _spawn(cmd::Cmd, stdios::SpawnIOs, tok::MaybeToken=default_cancel_token())
    isempty(cmd.exec) && throw(ArgumentError("cannot spawn empty command"))
    return _spawn_primitive(cmd.exec[1], cmd, stdios, tok)
end

# assume that having a ProcessChain means that the stdio are setup
function _spawn(cmds::AbstractCmd, stdios::SpawnIOs, tok::MaybeToken=default_cancel_token())
    return _spawn(cmds, stdios, ProcessChain(), tok)
end

# helper function for making a copy of a SpawnIOs, with replacement
function _stdio_copy(stdios::SpawnIOs, fd::Int, @nospecialize replace)
    nio = max(fd, length(stdios))
    new = SpawnIOs(undef, nio)
    copyto!(fill!(new, devnull), stdios)
    new[fd] = replace
    return new
end

# The stream that a redirect of a command sets up, and whether to close it after spawning.
# `N>&M` makes stream `N` a copy of the command's stream `M` as it is at that point.
function _setup_redirect(redirect::CmdRedirect, stdios::SpawnIOs)
    handle = redirect.handle
    if handle isa DupRedirect
        fd = handle.fd + 1
        return (fd <= length(stdios) ? stdios[fd] : devnull), false
    end
    return setup_stdio(handle, redirect.readable)
end

function _spawn(redirect::CmdRedirect, stdios::SpawnIOs, tok::MaybeToken=default_cancel_token())
    fdnum = redirect.stream_no + 1
    io, close_io = _setup_redirect(redirect, stdios)
    try
        stdios = _stdio_copy(stdios, fdnum, io)
        return _spawn(redirect.cmd, stdios, tok)
    finally
        close_io && close_stdio(io)
    end
end

function _spawn(redirect::CmdRedirect, stdios::SpawnIOs, chain::ProcessChain, tok::MaybeToken)
    fdnum = redirect.stream_no + 1
    io, close_io = _setup_redirect(redirect, stdios)
    try
        stdios = _stdio_copy(stdios, fdnum, io)
        return _spawn(redirect.cmd, stdios, chain, tok)
    finally
        close_io && close_stdio(io)
    end
end

function _spawn(cmds::OrCmds, stdios::SpawnIOs, chain::ProcessChain, tok::MaybeToken)
    in_pipe, out_pipe = link_pipe(false, false)
    try
        stdios_left = _stdio_copy(stdios, 2, out_pipe)
        _spawn(cmds.a, stdios_left, chain, tok)
        stdios_right = _stdio_copy(stdios, 1, in_pipe)
        _spawn(cmds.b, stdios_right, chain, tok)
    finally
        close_pipe_sync(out_pipe)
        close_pipe_sync(in_pipe)
    end
    return chain
end

function _spawn(cmds::ErrOrCmds, stdios::SpawnIOs, chain::ProcessChain, tok::MaybeToken)
    in_pipe, out_pipe = link_pipe(false, false)
    try
        stdios_left = _stdio_copy(stdios, 3, out_pipe)
        _spawn(cmds.a, stdios_left, chain, tok)
        stdios_right = _stdio_copy(stdios, 1, in_pipe)
        _spawn(cmds.b, stdios_right, chain, tok)
    finally
        close_pipe_sync(out_pipe)
        close_pipe_sync(in_pipe)
    end
    return chain
end

function _spawn(cmds::AndCmds, stdios::SpawnIOs, chain::ProcessChain, tok::MaybeToken)
    _spawn(cmds.a, stdios, chain, tok)
    _spawn(cmds.b, stdios, chain, tok)
    return chain
end

function _spawn(cmd::Cmd, stdios::SpawnIOs, chain::ProcessChain, tok::MaybeToken)
    isempty(cmd.exec) && throw(ArgumentError("cannot spawn empty command"))
    pp = _spawn_primitive(cmd.exec[1], cmd, stdios, tok)
    push!(chain.processes, pp)
    return chain
end


# open the child end of each element of `stdios`, and initialize the parent end
function setup_stdios(f, stdios::Vector{Redirectable})
    nstdio = length(stdios)
    open_io = SpawnIOs(undef, nstdio)
    close_io = falses(nstdio)
    try
        for i in 1:nstdio
            open_io[i], close_io[i] = setup_stdio(stdios[i], i == 1)
        end
        pp = f(open_io)
        return pp
    finally
        for i in 1:nstdio
            close_io[i] && close_stdio(open_io[i])
        end
    end
end

function setup_stdio(stdio::PipeEndpoint, child_readable::Bool)
    if stdio.status == StatusInit
        # if the PipeEndpoint isn't open, set it to the parent end
        # and pass the other end to the child
        rd, wr = link_pipe(!child_readable, child_readable)
        try
            open_pipe!(stdio, child_readable ? wr : rd)
        catch
            close_pipe_sync(rd)
            close_pipe_sync(wr)
            rethrow()
        end
        child = child_readable ? rd : wr
        return (child, true)
    end
    # if it's already open, assume that it's already the child end
    # (since we can't do anything else)
    return (stdio, false)
end

function setup_stdio(stdio::Pipe, child_readable::Bool)
    if stdio.in.status == StatusInit && stdio.out.status == StatusInit
        link_pipe!(stdio)
    end
    io = child_readable ? stdio.out : stdio.in
    return (io, false)
end

setup_stdio(stdio::AbstractPipe, readable::Bool) =
    setup_stdio(readable ? pipe_reader(stdio) : pipe_writer(stdio), readable)

function setup_stdio(stdio::IOStream, child_readable::Bool)
    io = RawFD(fd(stdio))
    return (io, false)
end

function setup_stdio(stdio::FileRedirect, child_readable::Bool)
    if child_readable
        attr = JL_O_RDONLY
        perm = zero(S_IRUSR)
    else
        attr = JL_O_WRONLY | JL_O_CREAT
        attr |= stdio.append ? JL_O_APPEND : JL_O_TRUNC
        perm = S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH
    end
    io = Filesystem.open(stdio.filename, attr, perm)
    return (io, true)
end

# Whether `ex` is the error of the last failed write into `pipe` because no reader is left.
# Windows reports this as `EOF` (libuv/libuv#4562).
function isepipe(pipe::PipeEndpoint, ex)
    ex isa IOError && (ex.code == UV_EPIPE || ex.code == UV_EOF) || return false
    iolock_begin()
    found = ex === pipe.writeerror
    iolock_end()
    return found
end

# incrementally move data between an arbitrary IO and a system Pipe,
# including copying the EOF (shutdown) when finished
# TODO: probably more efficient (when valid) to use `stdio` directly as the
#       PipeEndpoint buffer field in some cases
function setup_stdio(stdio::IO, child_readable::Bool)
    parent = PipeEndpoint()
    rd, wr = link_pipe(!child_readable, child_readable)
    try
        open_pipe!(parent, child_readable ? wr : rd)
    catch
        close_pipe_sync(rd)
        close_pipe_sync(wr)
        rethrow()
    end
    child = child_readable ? rd : wr
    try
        let in = (child_readable ? parent : stdio),
            out = (child_readable ? stdio : parent),
            t = @async try
                write(in, out)
            catch ex
                # As with a file, the child may leave input unread. Its exit status reports failures.
                # An equal `IOError` from the source is ignored too, as it has no identity.
                if !isepipe(parent, ex)
                    @warn "Process I/O error" exception=(ex, catch_backtrace())
                    rethrow()
                end
            finally
                close(parent)
            end
            return (SyncCloseFD(child, t), true)
        end
    catch
        close_pipe_sync(child)
        rethrow()
    end
end

close_stdio(stdio) = close(stdio)
close_stdio(stdio::OS_HANDLE) = close_pipe_sync(stdio)
close_stdio(stdio::SyncCloseFD) = close_stdio(stdio.fd)

# INTERNAL
# pad out stdio to have at least three elements,
# passing either `devnull` or the corresponding `stdio`
# A Redirectable can be any of:
#   - A system IO handle, to be passed to the child
#   - An uninitialized pipe, to be created
#   - devnull (to pass /dev/null for 0-2, or to leave undefined for fd > 2)
#   - An Filesystem.File or IOStream object to redirect the output to
#   - A FileRedirect, containing a string specifying a filename to be opened for the child

spawn_opts_swallow(stdios::StdIOSet) = Redirectable[stdios...]
spawn_opts_inherit(stdios::StdIOSet) = Redirectable[stdios...]
spawn_opts_swallow(in::Redirectable=devnull, out::Redirectable=devnull, err::Redirectable=devnull, extra::Redirectable...) =
    Redirectable[in, out, err, extra...]
# pass original descriptors to child processes by default, because we might
# have already exhausted and closed the libuv object for our standard streams.
# ref issue #8529
spawn_opts_inherit(in::Redirectable=RawFD(0), out::Redirectable=RawFD(1), err::Redirectable=RawFD(2), extra::Redirectable...) =
    Redirectable[in, out, err, extra...]

function eachline(cmd::AbstractCmd; keep::Bool=false, cancel::CancelTokenArg=DEFAULT_CANCEL,
                  delim::AbstractChar='\n')
    tok = resolve_cancel_token(cancel)
    @cancel_check tok
    out = PipeEndpoint()
    processes = _spawn(cmd, Redirectable[devnull, out, stderr], tok)
    # if the user consumes all the data, also check process exit status for success
    ondone = () -> (success(processes; cancel=tok) || pipeline_error(processes); nothing)
    return EachLine(out; keep, ondone, cancel=tok, delim)::EachLine
end

"""
    open(command, mode::AbstractString, stdio=devnull)

Run `command` asynchronously. Like `open(command, stdio; read, write)` except specifying
the read and write flags via a mode string instead of keyword arguments.
Possible mode strings are:

| Mode | Description | Keywords                         |
|:-----|:------------|:---------------------------------|
| `r`  | read        | none                             |
| `w`  | write       | `write = true`                   |
| `r+` | read, write | `read = true, write = true`      |
| `w+` | read, write | `read = true, write = true`      |
"""
function open(cmds::AbstractCmd, mode::AbstractString, stdio::Redirectable=devnull;
              cancel::CancelTokenArg=DEFAULT_CANCEL)
    if mode == "r+" || mode == "w+"
        return open(cmds, stdio, read = true, write = true; cancel)
    elseif mode == "r"
        return open(cmds, stdio; cancel)
    elseif mode == "w"
        return open(cmds, stdio, write = true; cancel)
    else
        throw(ArgumentError("mode must be \"r\", \"w\", \"r+\", or \"w+\", not $(repr(mode))"))
    end
end

# return a Process object to read-to/write-from the pipeline
"""
    open(command, stdio=devnull; write::Bool = false, read::Bool = !write)

Start running `command` asynchronously, and return a `process::IO` object.  If `read` is
true, then reads from the process come from the process's standard output and `stdio` optionally
specifies the process's standard input stream.  If `write` is true, then writes go to
the process's standard input and `stdio` optionally specifies the process's standard output
stream.
The process's standard error stream is connected to the current global `stderr`.
"""
function open(cmds::AbstractCmd, stdio::Redirectable=devnull; write::Bool=false, read::Bool=!write,
              cancel::CancelTokenArg=DEFAULT_CANCEL)
    tok = resolve_cancel_token(cancel)
    if read && write
        stdio === devnull || throw(ArgumentError("no stream can be specified for `stdio` in read-write mode"))
        in = PipeEndpoint()
        out = PipeEndpoint()
        processes = _spawn(cmds, Redirectable[in, out, stderr], tok)
        processes.in = in
        processes.out = out
    elseif read
        out = PipeEndpoint()
        processes = _spawn(cmds, Redirectable[stdio, out, stderr], tok)
        processes.out = out
    elseif write
        in = PipeEndpoint()
        processes = _spawn(cmds, Redirectable[in, stdio, stderr], tok)
        processes.in = in
    else
        stdio === devnull || throw(ArgumentError("no stream can be specified for `stdio` in no-access mode"))
        processes = _spawn(cmds, Redirectable[devnull, devnull, stderr], tok)
    end
    return processes
end

"""
    open(f::Function, command, args...; kwargs...)

Similar to `open(command, args...; kwargs...)`, but calls `f(stream)` on the
resulting process stream, then closes the input stream and waits for the process
to complete. Return the value returned by `f` on success. Throw an error if the
process failed, or if the process attempts to print anything to stdout.
"""
function open(f::Function, cmds::AbstractCmd, args...; kwargs...)
    P = open(cmds, args...; kwargs...)
    function waitkill(P::Union{Process,ProcessChain})
        close(P)
        # shortly after we hope it starts cleanup and dies (from closing
        # stdio), we kill the process with SIGTERM (15) so that we can proceed
        # with throwing the error and hope it will exit soon from that
        local t = Timer(2) do t
            process_running(P) && kill(P)
        end
        # pass false to indicate that we do not care about data-races on the
        # Julia stdio objects after this point, since we already know this is
        # an error path and the state of them is fairly unpredictable anyways
        # in that case. Since we closed P some of those should come crumbling
        # down already, and we don't want to throw that error here either.
        wait(P, false)
        close(t)
    end
    ret = try
        f(P)
    catch
        waitkill(P)
        rethrow()
    end
    close(P.in)
    closestdio = @async begin
        # wait for P to complete (including sync'd), then mark the output streams for EOF (if applicable to that stream type)
        wait(P)
        err = P.err
        applicable(closewrite, err) && closewrite(err)
        out = P.out
        applicable(closewrite, out) && closewrite(out)
        nothing
    end
    # now verify that the output stream is at EOF, and the user didn't fail to consume it successfully
    # (we do not currently verify the user dealt with the stderr stream)
    if !(eof(P.out)::Bool)
        waitkill(P)
        throw(_UVError("open(do)", UV_EPIPE))
    end
    # make sure to closestdio is completely done to avoid data-races later
    wait(closestdio)
    success(P) || pipeline_error(P)
    return ret
end

"""
    read(command::Cmd)

Run `command` and return the resulting output as an array of bytes.
"""
function read(cmd::AbstractCmd; cancel::CancelTokenArg=DEFAULT_CANCEL)
    tok = resolve_cancel_token(cancel)
    @cancel_check tok
    procs = open(cmd, "r", devnull; cancel=tok)
    bytes = read(procs.out::PipeEndpoint; cancel=tok)
    success(procs; cancel=tok) || pipeline_error(procs)
    return bytes::Vector{UInt8}
end

"""
    read(command::Cmd, String)

Run `command` and return the resulting output as a `String`.
"""
read(cmd::AbstractCmd, ::Type{String}; cancel::CancelTokenArg=DEFAULT_CANCEL) =
    String(read(cmd; cancel))::String

"""
    Base.CmdOutput(text::AbstractString, separator::AbstractChar = '\\n';
                   exitcode::Integer = 0, termsignal::Integer = 0)

Represent the standard output `text` of a command, the result of calling a command.

Iterating over it yields the lines of `text` as `AbstractString`s. A line ends with the ASCII
character `separator`, and a final separator adds no empty line. So with newlines,
`"a\\n\\nb\\n"` has the lines `"a"`, `""` and `"b"`, and `"\\n"` has one empty line. As in
[`readlines`](@ref), `"\\r\\n"` also ends a line when `separator` is `'\\n'`. The separator
is `'\\0'` for a command called with [`nul`](@ref), and `'\\n'` otherwise.
Like the characters of a `String`, the lines are found by iterating, so [`length`](@ref)
takes time proportional to the length of `text`, and there is no indexing.
Use [`collect`](@ref) to get a vector of lines, and [`readlines`](@ref) to split `text` at
newlines whatever the separator.

[`String`](@ref) returns `text` without its trailing separators, as command substitution in a
shell does with newlines. [`print`](@ref) writes the same text, so string interpolation
inserts the output as a shell would. [`write`](@ref) writes `text` unchanged, and so does
passing the output to another command. The REPL shows each line on a line of its own, which
for newline-separated output is `text` as a terminal shows it.

The fields `exitcode` and `termsignal` hold the exit code of the last process of the command
and the signal that ended it, or 0, as the fields of the same names of a process do.
[`success`](@ref) tells whether both are 0. Only a command called with [`okstatus`](@ref) or
marked with [`ignorestatus`](@ref) can return an output for which they are not.

# Examples
```jldoctest
julia> output = Base.CmdOutput("b\\na\\n\\n");

julia> collect(output) == ["b", "a", ""]
true

julia> String(output)
"b\\na"

julia> "<\$output>"
"<b\\na>"

julia> collect(Base.CmdOutput("a b\\0c\\0", '\\0')) == ["a b", "c"]
true
```

!!! compat "Julia 1.15"
    This type requires at least Julia 1.15.
"""
struct CmdOutput
    text::String
    separator::Char
    exitcode::Int
    termsignal::Int32
    function CmdOutput(text::AbstractString, separator::AbstractChar='\n';
                       exitcode::Integer=0, termsignal::Integer=0)
        isascii(separator) ||
            throw(ArgumentError("separator must be an ASCII character, not $(repr(separator))"))
        return new(String(text), separator, exitcode, termsignal)
    end
end

eltype(::Type{CmdOutput}) = SubString{String}
IteratorSize(::Type{CmdOutput}) = SizeUnknown()
isempty(output::CmdOutput) = isempty(output.text)
success(output::CmdOutput) = output.exitcode == 0 && output.termsignal == 0

# The last index of the line that ends with the separator `sep` at index `i` of `text`.
function line_stop(text::String, i::Int, sep::UInt8)
    i -= 1
    sep == UInt8('\n') && i > 0 && codeunit(text, i) == UInt8('\r') && (i -= 1)
    return i
end

function iterate(output::CmdOutput, start::Int=1)
    text = output.text
    start > ncodeunits(text) && return nothing
    sep = UInt8(output.separator)
    found = findnext(==(sep), codeunits(text), start)
    if isnothing(found)
        return raw_substring(text, start, ncodeunits(text) - start + 1), ncodeunits(text) + 1
    end
    return raw_substring(text, start, line_stop(text, found, sep) - start + 1), found + 1
end

function length(output::CmdOutput)
    text = output.text
    isempty(text) && return 0
    sep = UInt8(output.separator)
    unterminated = codeunit(text, ncodeunits(text)) != sep
    return count(==(sep), codeunits(text)) + unterminated
end

function last(output::CmdOutput)
    text = output.text
    isempty(text) && throw(ArgumentError("collection must be non-empty"))
    sep = UInt8(output.separator)
    stop = ncodeunits(text)
    codeunit(text, stop) == sep && (stop = line_stop(text, stop, sep))
    found = findprev(==(sep), codeunits(text), stop)
    start = isnothing(found) ? 1 : found + 1
    return raw_substring(text, start, stop - start + 1)
end

function strip_trailing_separators(output::CmdOutput)
    text = output.text
    sep = UInt8(output.separator)
    stop = ncodeunits(text)
    while stop > 0 && codeunit(text, stop) == sep
        stop = line_stop(text, stop, sep)
    end
    return raw_substring(text, 1, stop)
end

function String(output::CmdOutput)
    stripped = strip_trailing_separators(output)
    return ncodeunits(stripped) == ncodeunits(output.text) ? output.text : String(stripped)
end

print(io::IO, output::CmdOutput) = print(io, strip_trailing_separators(output))
write(io::IO, output::CmdOutput) = write(io, output.text)
readlines(output::CmdOutput; keep::Bool=false) = readlines(IOBuffer(output.text); keep)

function show(io::IO, output::CmdOutput)
    show(io, CmdOutput)
    print(io, '(')
    show(io, output.text)
    output.separator == '\n' || (print(io, ", "); show(io, output.separator))
    output.exitcode == 0 || print(io, ", exitcode=", output.exitcode)
    output.termsignal == 0 || print(io, ", termsignal=", output.termsignal)
    print(io, ')')
end

# The REPL adds the final newline itself.
show(io::IO, ::MIME"text/plain", output::CmdOutput) = (join(io, output, '\n'); nothing)

"""
    Base.CmdLines

Iterate over the lines of the output of a command while it runs, as a call with
[`stream`](@ref) returns.

The lines are split as for a [`Base.CmdOutput`](@ref), and the exit status is checked when the
iteration reaches the end of the output. [`close`](@ref) closes the output, so that a command
that still writes to it ends as when its reader goes away, and its exit status is not
checked. Passing the iterator to another command closes it once that command stops reading.

!!! compat "Julia 1.15"
    This type requires at least Julia 1.15.
"""
struct CmdLines{L <: EachLine}
    lines::L
    procs::Union{Process, ProcessChain}
end

iterate(lines::CmdLines, state...) = iterate(lines.lines, state...)
eltype(::Type{<:CmdLines}) = String
IteratorSize(::Type{<:CmdLines}) = SizeUnknown()
close(lines::CmdLines) = close(lines.procs.out)

"""
    (command::AbstractCmd)()
    (command::AbstractCmd)(input)
    (command::AbstractCmd)(source::AbstractCmd)

Run `command` on `input` and return its output, or connect `source` to `command`.

| Call                | Standard input                  | Result                                    |
|:--------------------|:--------------------------------|:------------------------------------------|
| `command()`         | none                            | [`Base.CmdOutput`](@ref)                  |
| `command(string)`   | `string`                        | `Base.CmdOutput`                          |
| `command(output)`   | the text of `output`, unchanged | `Base.CmdOutput`                          |
| `command(bytes)`    | `bytes`, unchanged              | `Base.CmdOutput`                          |
| `command(iterable)` | each element, then a newline    | `Base.CmdOutput`                          |
| `command(source)`   | the output of `source`          | `pipeline(source, command)`, not yet run  |

Here `bytes` is an `AbstractVector{UInt8}`, and `iterable` is any other iterable, such as a
vector or a generator. Its elements are written while the command runs, so a command that
reads only part of its input, as ``Iterators.countfrom() |> `head -n3` `` does, also works with
an endless iterator. With [`nul`](@ref), NUL characters take the place of newlines, and with
[`stream`](@ref), the call returns the lines while the command runs.

Like [`read`](@ref), throw a [`ProcessFailedException`](@ref) if a process fails, unless
[`okstatus`](@ref) accepts its exit code.
A command that stops reading its standard input early, as `head` does, is not a failure,
and the rest of the input is discarded.
With `|>`, commands and Julia functions chain from left to right, so
``["b", "a"] |> `sort` |> first`` is `"a"`.

# Examples
```julia-repl
julia> "abc" |> `tr a-z A-Z`
ABC

julia> ["abcd", "abc", "def"] |> `grep abc` .|> uppercase |> `sort`
ABC
ABCD
```

!!! compat "Julia 1.15"
    Calling a command requires at least Julia 1.15.
"""
(cmd::AbstractCmd)() = call_command(cmd, devnull, '\n', nothing, false)
(cmd::AbstractCmd)(input) = call_command(cmd, input, '\n', nothing, false)
(cmd::AbstractCmd)(source::AbstractCmd) = pipeline(source, cmd)

# Run `cmd` on `input`, accept the exit codes `codes` for its last process (or only 0 if
# `codes` is `nothing`), and split its output into lines that end with `separator`, which
# are collected or, if `streamed`, returned as an iterator.
call_command(cmd::AbstractCmd, ::DevNull, separator::Char, codes, streamed::Bool) =
    collect_output(open(cmd, "r", devnull), separator, codes, streamed)
call_command(cmd::AbstractCmd, input::AbstractString, separator::Char, codes, streamed::Bool) =
    collect_output(open(cmd, "r", IOBuffer(String(input))), separator, codes, streamed)
call_command(cmd::AbstractCmd, input::CmdOutput, separator::Char, codes, streamed::Bool) =
    call_command(cmd, input.text, separator, codes, streamed)
call_command(cmd::AbstractCmd, input::AbstractVector{UInt8}, separator::Char, codes,
             streamed::Bool) =
    collect_output(open(cmd, "r", IOBuffer(input)), separator, codes, streamed)
call_command(cmd::AbstractCmd, source::AbstractCmd, separator::Char, codes, streamed::Bool) =
    call_command(pipeline(source, cmd), devnull, separator, codes, streamed)
function call_command(cmd::AbstractCmd, input, separator::Char, codes, streamed::Bool)
    started = iterate(input)
    procs = open(cmd, "r+")
    writer = @async try
        buf = IOBuffer()
        next = started
        while !isnothing(next)
            print(buf, next[1])
            write(buf, separator)
            position(buf) >= SZ_UNBUFFERED_IO && write(procs.in, take!(buf))
            next = iterate(input, next[2])
        end
        write(procs.in, take!(buf))
    catch ex
        # The command may leave input unread. Its exit status reports failures.
        isepipe(procs.in, ex) || rethrow()
    finally
        close(procs.in)
        input isa CmdLines && close(input)
    end
    return collect_output(procs, separator, codes, streamed, writer)
end

function collect_output(procs::Union{Process, ProcessChain}, separator::Char, codes,
                        streamed::Bool, writer::Union{Task, Nothing}=nothing)
    if streamed
        ondone = () -> (check_status(procs, codes, writer); nothing)
        return CmdLines(EachLine(procs.out; ondone, delim=separator), procs)
    end
    text = read(procs.out, String)
    final = check_status(procs, codes, writer)
    return CmdOutput(text, separator; exitcode=final.exitcode, termsignal=final.termsignal)
end

# Wait for `writer` and `procs`, throw a `ProcessFailedException` unless every process
# succeeded, where the last one may exit with a code in `codes`, and return the last process.
function check_status(procs::Union{Process, ProcessChain}, codes, writer::Union{Task, Nothing})
    isnothing(writer) || wait(writer)
    final = procs isa Process ? procs : last(procs.processes)
    if isnothing(codes)
        success(procs) || pipeline_error(procs)
    else
        wait(procs)
        failed = filter(procs isa Process ? [procs] : procs.processes) do p
            accepted = p === final ? p.exitcode in codes : p.exitcode == 0
            return !(p.cmd.ignorestatus || p.termsignal == 0 && accepted)
        end
        isempty(failed) || throw(ProcessFailedException(failed))
    end
    return final
end

# An input marked for the next command, with the character that ends each of its lines, the
# exit codes accepted for the command's last process (or `nothing` for only 0), and whether
# the call returns the lines while the command runs.
struct MarkedInput{T, C}
    input::T
    separator::Char
    codes::C
    streamed::Bool
end

"""
    nul(input)
    nul

Mark `input` for the next command, so that NUL characters separate lines instead of newlines.

Each element of an iterable `input` is followed by `'\\0'`, and the output of the command is
split at `'\\0'`, as with `find -print0` and `xargs -0`. A string, bytes or a
[`Base.CmdOutput`](@ref) is passed unchanged, as without the marker, and a command as `input`
is connected as by [`pipeline`](@ref) and run at once. On its own, `nul` stands for no input,
as in ``nul |> `find . -print0` ``. The marker applies to the next command only, so
passing the output on to another command splits that command's output at newlines again.
Use [`readlines`](@ref) to split a NUL-separated output at newlines.

# Examples
```jldoctest
julia> collect(nul |> `printf 'a b\\0c\\0'`) == ["a b", "c"]
true

julia> ["a b", "c"] |> nul |> `xargs -0 printf '[%s]'`
[a b][c]
```

!!! compat "Julia 1.15"
    This function requires at least Julia 1.15.
"""
nul(input) = MarkedInput(input, '\0', nothing, false)
nul(input::MarkedInput) = MarkedInput(input.input, '\0', input.codes, input.streamed)

# The marker returned by `okstatus(codes)`.
struct OkStatus{C}
    codes::C
end

"""
    okstatus(codes)(input)
    okstatus(codes)

Mark `input` for the next command, so that its last process may exit with any code in `codes`.

`codes` is the complete set of accepted exit codes, checked with `in`. For example, `grep`
exits with code 1 if no line matches, so `okstatus(0:1)` accepts both outcomes, while
`okstatus(1)` requires that no line matches. The other processes of a pipeline must still exit
with code 0, and a process ended by a signal still fails. The exit code is stored in the
returned [`Base.CmdOutput`](@ref), and [`success`](@ref) tells whether it is 0. On its own,
`okstatus(codes)` stands for no input. Like [`nul`](@ref), with which it combines, the marker
applies to the next command only.

# Examples
```jldoctest
julia> output = ["a", "b"] |> okstatus(0:1) |> `grep c`;

julia> success(output), output.exitcode, isempty(output)
(false, 1, true)

julia> ["a", "b"] |> okstatus(0:1) |> `grep a`
a
```

!!! compat "Julia 1.15"
    This function requires at least Julia 1.15.
"""
okstatus(codes) = OkStatus(codes)

(marker::OkStatus)(input) = MarkedInput(input, '\n', marker.codes, false)
(marker::OkStatus)(input::MarkedInput) =
    MarkedInput(input.input, input.separator, marker.codes, input.streamed)

"""
    stream(input)
    stream

Mark `input` for the next command, so that calling it returns the lines while it runs.

The call then returns a [`Base.CmdLines`](@ref), an iterator over the lines, instead of a
[`Base.CmdOutput`](@ref), so a large or endless output can be processed line by line. The
lines are split as for `CmdOutput`. When the iteration reaches the end of the output, the exit
status is checked and a failure throws as usual, while [`okstatus`](@ref) still decides which
exit codes to accept. The exit code itself is not returned. If the iteration stops early, the
command is not checked, and [`close`](@ref) on the iterator ends a command that still writes.
Passing the iterator to another command writes its lines while both commands run, and closes
it once that command stops reading.
On its own, `stream` stands for no input, so ``stream |> `cmd` `` does what
``eachline(`cmd`)`` does. Like [`nul`](@ref) and `okstatus`, with which it combines, the
marker applies to the next command only.

# Examples
```jldoctest
julia> [uppercase(line) for line in stream |> `printf 'a\\nb\\n'`]
2-element Vector{String}:
 "A"
 "B"

julia> stream |> `printf 'b\\na\\n'` |> `sort`
a
b
```

!!! compat "Julia 1.15"
    This function requires at least Julia 1.15.
"""
stream(input) = MarkedInput(input, '\n', nothing, true)
stream(input::MarkedInput) = MarkedInput(input.input, input.separator, input.codes, true)

# A marker on its own stands for no input.
const CmdMarker = Union{OkStatus, typeof(nul), typeof(stream)}
(marker::OkStatus)(other::CmdMarker) = marker(other(devnull))
nul(marker::CmdMarker) = nul(marker(devnull))
stream(marker::CmdMarker) = stream(marker(devnull))

(cmd::AbstractCmd)(input::MarkedInput) =
    call_command(cmd, input.input, input.separator, input.codes, input.streamed)
(cmd::AbstractCmd)(marker::CmdMarker) = cmd(marker(devnull))

"""
    run(command, args...; wait::Bool = true)

Run a command object, constructed with backticks (see the [Running External Programs](@ref)
section in the manual). Throws an error if anything goes wrong, including the process
exiting with a non-zero status (when `wait` is true).

The `args...` allow you to pass through file descriptors to the command, and are ordered
like regular unix file descriptors (eg `stdin, stdout, stderr, FD(3), FD(4)...`).

If `wait` is false, the process runs asynchronously. You can later [`wait`](@ref) for it
and check its exit status by calling `success` on the returned process object. If the
`command` spawns only a single process, a `Process` object is returned and the
exit code can be retrieved via the `exitcode` field; see [`wait`](@ref) for more details.

When `wait` is false, the process' I/O streams are directed to `devnull`.
When `wait` is true, I/O streams are shared with the parent process.
Use [`pipeline`](@ref) to control I/O redirection.

See also: [`Cmd`](@ref).
"""
function run(cmds::AbstractCmd, args...; wait::Bool = true, cancel::CancelTokenArg=DEFAULT_CANCEL)
    tok = resolve_cancel_token(cancel)
    @cancel_check tok
    if wait
        ps = _spawn(cmds, spawn_opts_inherit(args...), tok)
        success(ps; cancel=tok) || pipeline_error(ps)
    else
        stdios = spawn_opts_swallow(args...)
        ps = _spawn(cmds, stdios, tok)
        # for each stdio input argument, guess whether the user
        # passed a `stdio` placeholder object as input, and thus
        # might be able to use the return AbstractProcess as an IO object
        # (this really only applies to PipeEndpoint, Pipe, TCPSocket, or an AbstractPipe wrapping one of those)
        if length(stdios) > 0
            in = stdios[1]
            isa(in, IO) && (ps.in = in)
            if length(stdios) > 1
                out = stdios[2]
                isa(out, IO) && (ps.out = out)
                if length(stdios) > 2
                    err = stdios[3]
                    isa(err, IO) && (ps.err = err)
                end
            end
        end
    end
    return ps
end

# some common signal numbers that are usually available on all platforms
# and might be useful as arguments to `kill`, testing against `Process.termsignal`,
# or `SignalCondition`
const SIGHUP   = 1
const SIGINT   = 2
const SIGQUIT  = 3 # !windows
const SIGKILL  = 9
const SIGUSR1  = Sys.isbsd() ? 30 : 10 # !windows
const SIGUSR2  = Sys.isbsd() ? 31 : 12 # !windows
const SIGPIPE  = 13 # !windows
const SIGALRM  = 14 # !windows
const SIGTERM  = 15
const SIGCHLD  = Sys.isbsd() ? 20 : 17 # !windows
const SIGCONT  = Sys.isbsd() ? 19 : 18 # !windows
const SIGWINCH = 28
const SIGINFO  = 29 # apple/BSD only; use SIGUSR1 on linux

for sig in (:SIGHUP, :SIGINT, :SIGQUIT, :SIGKILL, :SIGUSR1, :SIGUSR2, :SIGPIPE, :SIGALRM,
            :SIGTERM, :SIGCHLD, :SIGCONT, :SIGWINCH, :SIGINFO)
    doc = """
        Base.$sig

    The number of `$sig` on this platform, for use with [`kill`](@ref) and
    [`SignalCondition`](@ref), or to compare with the `termsignal` of a process. The table
    under [`SignalCondition`](@ref) lists which signals each platform has.
    """
    if sig === :SIGINFO
        doc *= """

        Linux has no `SIGINFO`, and 29 is `SIGIO` there.
        """
    end
    @eval @doc $doc $sig
end

"""
    Base.sigrtmin()

Return the number of the first real-time signal that programs may use, which C calls
`SIGRTMIN`. Real-time signals are numbered from `sigrtmin()` to [`sigrtmax()`](@ref Base.sigrtmax),
so C's `SIGRTMIN+n` is `Base.sigrtmin() + n`. The value depends on the C library, and can be
decided at run time. Throws an error on platforms without real-time signals, such as macOS
and Windows.
"""
function sigrtmin()
    sig = ccall(:jl_sigrtmin, Cint, ())
    sig < 0 && error("real-time signals are not available on this platform")
    return Int(sig)
end

"""
    Base.signal_name(signum::Integer)::Union{String,Nothing}

Return the name of signal `signum` on this platform, such as `"SIGTERM"`, or `nothing` if it
has none. Real-time signals are named from [`sigrtmin`](@ref Base.sigrtmin), as in
`"SIGRTMIN+2"`.

# Examples
```julia
julia> Base.signal_name(Base.SIGTERM)
"SIGTERM"

julia> p = run(`sleep 10`, wait=false); kill(p); wait(p); Base.signal_name(p.termsignal)
"SIGTERM"
```

!!! compat "Julia 1.14"
    This function requires at least Julia 1.14.
"""
function signal_name(signum::Integer)
    typemin(Cint) <= signum <= typemax(Cint) || return nothing
    name = ccall(:jl_signal_name, Cstring, (Cint,), signum)
    name == C_NULL || return unsafe_string(name)
    rtmin = ccall(:jl_sigrtmin, Cint, ())
    0 < rtmin <= signum <= ccall(:jl_sigrtmax, Cint, ()) || return nothing
    return "SIGRTMIN+$(signum - rtmin)"
end

"""
    Base.sigrtmax()

Return the number of the last real-time signal, which C calls `SIGRTMAX`. See
[`sigrtmin`](@ref Base.sigrtmin).
"""
function sigrtmax()
    sig = ccall(:jl_sigrtmax, Cint, ())
    sig < 0 && error("real-time signals are not available on this platform")
    return Int(sig)
end

function test_success(proc::Process)
    @assert process_exited(proc) "process did not exit successfully"
    if proc.exitcode < 0
        #TODO: this codepath is not currently tested
        throw(_UVError("could not start process " * repr(proc.cmd), proc.exitcode))
    end
    return proc.exitcode == 0 && proc.termsignal == 0
end

function success(x::Process; cancel::CancelTokenArg=DEFAULT_CANCEL)
    wait(x; cancel)
    return test_success(x)
end
success(procs::Vector{Process}; cancel::CancelTokenArg=DEFAULT_CANCEL) =
    mapreduce(p -> success(p; cancel), &, procs)
success(procs::ProcessChain; cancel::CancelTokenArg=DEFAULT_CANCEL) =
    success(procs.processes; cancel)

"""
    success(command)

Run a command object, constructed with backticks (see the [Running External Programs](@ref)
section in the manual), and tell whether it was successful (exited with a code of 0).
An exception is raised if the process cannot be started.
"""
function success(cmd::AbstractCmd; cancel::CancelTokenArg=DEFAULT_CANCEL)
    tok = resolve_cancel_token(cancel)
    @cancel_check tok
    return success(_spawn(cmd, tok); cancel=tok)
end


"""
    ProcessFailedException

Indicates problematic exit status of a process.
When running commands or pipelines, this is thrown to indicate
a nonzero exit code was returned (i.e. that the invoked process failed).
"""
struct ProcessFailedException <: Exception
    procs::Vector{Process}
end
ProcessFailedException(proc::Process) = ProcessFailedException([proc])

function showerror(io::IO, err::ProcessFailedException)
    if length(err.procs) == 1
        proc = err.procs[1]
        println(io, "failed process: ", proc, " [", proc.exitcode, "]")
    else
        println(io, "failed processes:")
        for proc in err.procs
            println(io, "  ", proc, " [", proc.exitcode, "]")
        end
    end
end

function pipeline_error(proc::Process)
    if !proc.cmd.ignorestatus
        throw(ProcessFailedException(proc))
    end
    nothing
end

function pipeline_error(procs::ProcessChain)
    failed = Process[]
    for p = procs.processes
        if !test_success(p) && !p.cmd.ignorestatus
            push!(failed, p)
        end
    end
    isempty(failed) && return nothing
    throw(ProcessFailedException(failed))
end

"""
    kill(p::Process, signum=Base.SIGTERM)

Send a signal to a process. The default is to terminate the process.
Returns successfully if the process has already exited, but throws an
error if killing the process failed for other reasons (e.g. insufficient
permissions).
"""
function kill(p::Process, signum::Integer=SIGTERM)
    iolock_begin()
    if process_running(p)
        @assert p.handle != C_NULL "invalid handle"
        err = ccall(:uv_process_kill, Int32, (Ptr{Cvoid}, Int32), p.handle, signum)
        if err != 0 && err != UV_ESRCH
            throw(_UVError("kill", err))
        end
    end
    iolock_end()
    nothing
end
kill(ps::Vector{Process}, signum::Integer=SIGTERM) = for p in ps; kill(p, signum); end
kill(ps::ProcessChain, signum::Integer=SIGTERM) = kill(ps.processes, signum)

"""
    kill(pid::Integer, signum=Base.SIGTERM)

Send a signal to the process with ID `pid`, which need not have been started by Julia.
Throws an error if that fails, for example because no such process exists or because of
insufficient permissions.

On Windows, `SIGINT`, `SIGQUIT`, `SIGTERM` and `SIGKILL` all end the process, and `0` only
checks that it exists. Other signals throw an error.

!!! compat "Julia 1.14"
    This method requires at least Julia 1.14.
"""
function kill(pid::Integer, signum::Integer=SIGTERM)
    err = ccall(:uv_kill, Cint, (Cint, Cint), pid, signum)
    err == 0 || throw(_UVError("kill", err))
    nothing
end

"""
    getpid(process)::Int32

Get the child process ID, if it still exists.

!!! compat "Julia 1.1"
    This function requires at least Julia 1.1.
"""
function Libc.getpid(p::Process)
    # TODO: due to threading, this method is only weakly synchronized with the user application
    iolock_begin()
    ppid = Int32(0)
    if p.handle != C_NULL # e.g. process_running
        ppid = ccall(:jl_uv_process_pid, Int32, (Ptr{Cvoid},), p.handle)
    end
    iolock_end()
    ppid <= 0 && throw(_UVError("getpid", UV_ESRCH))
    return ppid
end

## process status ##

"""
    process_running(p::Process)

Determine whether a process is currently running.
"""
process_running(s::Process) = s.handle != C_NULL
process_running(s::Vector{Process}) = any(process_running, s)
process_running(s::ProcessChain) = process_running(s.processes)

"""
    process_exited(p::Process)

Determine whether a process has exited.
"""
process_exited(s::Process) = !process_running(s)
process_exited(s::Vector{Process}) = all(process_exited, s)
process_exited(s::ProcessChain) = process_exited(s.processes)

process_signaled(s::Process) = (s.termsignal > 0)

function process_status(s::Process)
    return process_running(s) ? "ProcessRunning" :
           process_signaled(s) ? "ProcessSignaled(" * string(s.termsignal) * ")" :
           process_exited(s) ? "ProcessExited(" * string(s.exitcode) * ")" :
           error("process status error")
end

function wait(x::Process, syncd::Bool=true; cancel::CancelTokenArg=DEFAULT_CANCEL)
    tok = check_cancel_arg(cancel)
    if !process_exited(x)
        iolock_begin()
        if !process_exited(x)
            preserve_handle(x)
            lock(x.exitnotify)
            iolock_end()
            locked = true
            try
                locked = false
                wait(x.exitnotify, tok)
                locked = true
            finally
                locked && unlock(x.exitnotify)
                unpreserve_handle(x)
            end
        else
            iolock_end()
        end
    end
    # and make sure all sync'd Tasks are complete too
    syncd && for t in x.syncd
        wait(t, tok)
    end
    nothing
end

wait(x::ProcessChain, syncd::Bool=true; cancel::CancelTokenArg=DEFAULT_CANCEL) =
    foreach(p -> wait(p, syncd; cancel), x.processes)

show(io::IO, p::Process) = print(io, "Process(", p.cmd, ", ", process_status(p), ")")

# allow the elements of the Cmd to be accessed as an array or iterator
for f in (:length, :firstindex, :lastindex, :keys, :first, :last, :iterate)
    @eval $f(cmd::Cmd) = $f(cmd.exec)
end
Iterators.reverse(cmd::Cmd) = Iterators.reverse(cmd.exec)
eltype(::Type{Cmd}) = eltype(fieldtype(Cmd, :exec))
for f in (:iterate, :getindex)
    @eval $f(cmd::Cmd, i) = $f(cmd.exec, i)
end
