# Callable commands: design notes

Working notes for continuing the callable-commands work (JuliaLang/julia#20401) on another
computer. This file is not part of any PR. Delete it before a PR is opened from this branch.

State: 2026-12-30.

## Where things stand

| Branch | Content | State |
|---|---|---|
| `process-unread-input` | PR 1: a command may stop reading its standard input early | JuliaLang/julia#65909, open, pushed (21b36a7ef6) |
| `wip-callable-cmd-draft` | future PR 2: the 5 commits below, on top of PR 1, plus this file | unfinished, pushed to `origin` only |
| `eachline-cancel-kwargs` | fix of a master regression in keyword forwarding of `Union{Nothing, CancellationToken}` | JuliaLang/julia#65917, open |
| `cancel-token-none` | alternative to #65917: `CancellationToken()` instead of `nothing` | JuliaLang/julia#66219, open |

Commits of `wip-callable-cmd-draft` after PR 1:

1. process: Make commands callable (`Base.CmdOutput`)
2. process: Separate the lines of called commands with NUL on request (`nul`)
3. process: Accept further exit codes of called commands on request (`okstatus`)
4. io: Add a `delim` keyword to `eachline` and `readlines`
5. process: Return the lines of a called command while it runs on request (`stream`,
   `Base.CmdLines`)

The `spawn` and `read` tests and all doctests pass on the tip. PR 2 is on hold because of
the design question below: the result type at the end of a chain.

Related: JuliaLang/julia#65800 (JuliaLowering drops `cancel_handler` of `@ccall`; run the
`cancellation` tests with `JULIA_USE_FLISP_LOWERING=1`).

## Goal

From the issue discussion (comment of 2026-11-04): switch fluently between external programs
and Julia functions, left to right with `|>`.

```julia
julia> `echo -e abc\\ndef` |> `tac` |> readline
"def"

julia> "abc" |> `tr a-z A-Z`
"ABC"

julia> ["abcd", "abc", "def"] |> `grep abc` .|> uppercase |> `tac` |> last
"ABCD"
```

The user interface must be elegant, and an efficient implementation must be possible.

## Current implementation (tip of `wip-callable-cmd-draft`)

- `cmd()` and `cmd(input)` run the command and return a `Base.CmdOutput`. The input is
  `devnull`, a string, bytes, a `CmdOutput`, another command (builds a pipeline), or any
  iterable whose elements are written as lines while the command runs.
- `Base.CmdOutput` holds `text::String`, `separator::Char`, `exitcode`, `termsignal`.
  - Iteration yields the lines as `SubString{String}`, found lazily with a byte search.
    `length` and `last` have their own methods. No indexing, no `AbstractVector`.
  - `String(out)` and `print` drop the trailing separators, as `$(…)` in a shell does.
  - `write` and passing it to another command use the raw text.
  - The REPL shows one line per line, as a terminal does.
- Markers change how the next command is called: `nul`, `okstatus(codes)`, `stream`.
  They stack. A marker applies to the next command only. A marker without other input,
  as in ``stream |> `yes` ``, means empty standard input. A later marker of the same kind
  wins.
- `stream` makes the call return a `Base.CmdLines` (wraps `EachLine` and the processes).
  The exit status is checked at the end of the iteration. `close` closes the output, so a
  command that still writes ends as when its reader goes away. A command that gets a
  `CmdLines` as input closes it once it stops reading, so
  ``stream |> `yes` |> `head -n2` `` ends both commands.
- A loop that breaks without `close` leaves the command running until garbage collection.
  `eachline(filename)` and ``eachline(`cmd`)`` have the same gap. A general mechanism (for
  example a macro that closes the iterator of a `for` loop) belongs in a separate PR.

## Use cases

The result at the end of a chain is one of four kinds:

|           | eager                | lazy (streamed)         |
|-----------|----------------------|-------------------------|
| one text  | `String`             | an `IO` stream          |
| lines     | vector of lines      | iterator over lines     |

Further needs that do not depend on the kind:

- passing the output on to the next command,
- accepting further exit codes (`grep` exits with 1 if no line matches),
- NUL instead of newline as the line separator (`find -print0`, `xargs -0`).

## Inside a chain: stream

Inside a chain, streaming is the right default, so the question is only about the end of a
chain.

- Between two external commands, `pipeline` already streams through an OS pipe.
- An iterable input is already written by a separate task while the command runs, so an
  endless input such as ``Iterators.countfrom() |> `head -n3` `` works.
- A Julia function in the middle of a chain decides itself whether it needs everything
  (`filter`, `sort`) or works lazily (`Iterators.filter`).

Costs of streaming, all acceptable inside a chain:

- A failing exit status shows up only at the end, after later stages have consumed part of
  the output. Shells with `pipefail` behave the same.
- A stream can be traversed only once. The next stage traverses it once anyway.
- An open stream must be closed (see the `break` gap above).
- Julia code that reads from one command and writes into another needs a separate writer
  task, or the pipes deadlock. The implementation has one.
- Per-line overhead of `EachLine` (measured 2026-12-21 with `seq 1e6` on master):
  ``eachline(`cmd`)`` 528 ns/line, `stream` 593 ns/line, ``read(`cmd`, String)`` 38 ns/line.
  Most of the `EachLine` cost was the keyword-forwarding regression (#65917 brings
  `EachLine` from about 553 to 195 ns/line). Reading in chunks and splitting lazily could
  come closer to the bulk read.

## End of a chain: the open question

`Base.CmdOutput` holds two views of the same data: the text and the lines. A Julia type has
one supertype, so it cannot be an `AbstractString` and an `AbstractVector{String}` at once.
The two views claim the same function names: `iterate`, `length`, `filter`, `map`, `first`,
`last`, `getindex` and `==` mean characters for a string and lines for a collection.

Choosing the view by the data (a `String` for one line, lines otherwise) is rejected: the
same code would change its meaning with the number of lines. PowerShell does this (a single
result is unrolled to a scalar; `@(…)` forces an array) and it is a known trap. R added
`vapply` because `sapply` simplifies by the data. Perl and fish choose by syntax.

### fish (checked with fish 3.7)

- `(cmd)` gives a list with one element per line. It splits at newlines only, not at spaces.
  Only the final newline is dropped: `printf 'a\nb\n\n\n'` gives 4 elements. Empty output
  gives an empty list.
- One element for the whole output: `(cmd | string collect)`, or `"$(cmd)"` since fish 3.4.
  Outside quotes, `$(cmd)` is the same as `(cmd)`. Trailing newlines are removed.
- NUL-separated output: `cmd | string split0`.
- The exit status of the substitution is in `$status`, not in the value.

So fish defaults to the list of lines, and the caller chooses the string by syntax.

### Options

- **A.** `CmdOutput <: AbstractString` (the text without trailing separators).
  String functions work, but iteration yields characters, so ``for f in `ls`()`` silently
  loops over characters. Regular expressions still need `String`: `match`, `findnext` and
  `replace` throw for string types outside `DenseUTF8String` (base/regex.jl,
  base/strings/stringview.jl), and `occursin` copies. `eachline(s)` and `readlines(s)`
  take an `AbstractString` as a file name.
- **B.** The call returns a plain `String`; lines come from `readlines`, `eachline` and
  `stream`. Every string function works. Iteration yields characters. A `String` has no
  room for the exit code (`okstatus`). Passed on, the final newline is gone, so
  ``… |> `wc -l` `` counts one line less, unless string input gets a final newline as
  Bash's `<<<` does.
- **C.** `CmdOutput <: AbstractVector{SubString{String}}`, lines found lazily (`length` is a
  byte search, `getindex` builds a line-offset table on first use). Matches fish's default.
  All collection functions work, including ``out |> filter(endswith(".jl"))`` and
  `out == ["a", "b"]`. The string view costs `String(out)` or `only(out)`, as fish's costs
  the quotes. Passing on, `nul`, `okstatus` and the exit code stay as now.
- **D.** End every chain with a reader instead of a call. Base already has readers for
  commands, and they match fish's two forms (checked with the current build):

  ```julia
  `hostname` |> readchomp |> uppercase            # like (hostname | string collect)
  `ls` |> readlines |> filter(endswith(".jl"))    # like (ls)
  `ls` |> eachline                                # lazy lines
  open(`ls`)                                      # lazy text: an IO stream
  ```

  This removes the `()` from chains without input. `readline(::AbstractCmd)` is missing in
  Base (the issue comment defined it in startup.jl). For chains with input there are two
  ways:
  - D1: the call result (`CmdOutput`) also accepts the readers (`readlines` exists; add
    `read(out, String)` for `readchomp`, and `readline`). Every chain then ends the same
    way: ``"abc" |> `tr a-z A-Z` |> readchomp``.
  - D2: ``input |> `cmd` `` does not run the command but returns a command with the input
    attached, and only the reader at the end runs it. The four use cases then map onto
    `readchomp`, `readlines`, `open` and `eachline`, and the `stream` marker becomes
    unnecessary. Costs: the REPL shows the command, not its output, unless the chain ends
    in a reader or `run`. `okstatus` and `nul` would have to become command modifiers.
    This departs from the eager calls in the issue comment.

Current leaning: C, combined with D1. Not decided yet.

### Examples to compare the options

```julia
# 1. text into a string function
now: `hostname`() |> String |> uppercase
A:   `hostname`() |> uppercase
B:   `hostname`() |> uppercase
C:   `hostname`() |> only |> uppercase
D:   `hostname` |> readchomp |> uppercase

# 2. regular expression
now: match(r"(\d+) kB", String(`free`()))
B:   match(r"(\d+) kB", `free`())
D:   match(r"(\d+) kB", readchomp(`free`))

# 3. loop over lines
now, C: for f in `ls`() … end
B, D:   for f in eachline(`ls`) … end

# 4. filter lines
C:   `ls`() |> filter(endswith(".jl"))
D:   `ls` |> readlines |> filter(endswith(".jl"))

# 5. lines of a command with input
now: collect(["b", "a"] |> `sort`)
C:   ["b", "a"] |> `sort`
D1:  ["b", "a"] |> `sort` |> readlines

# 6. pass the output on
all but B: `ls`() |> `wc -l`

# 7. exit code
now, A, C: okstatus(0:1) |> `diff a b` |> success
```

Facts behind the examples: `filter(f)` returns `Fix1(filter, f)` (base/array.jl), so
`|> filter(…)` works for any collection. `filter` has no method for a plain iterable, so the
current `CmdOutput` needs `collect` first.

## Decisions so far

- Markers instead of keywords or `Cmd` suffixes. Markers stack, apply to the next command
  only, stand for empty input on their own, and the later one of a kind wins.
- `okstatus(codes)` takes the complete set of accepted codes, for the last process only.
- `stream` is part of PR 2 (was split off because of the leak, which is fixed now).
- No `++` and no n-ary `|>`.
- No result type that depends on the data.
- The `break`-without-`close` gap is handled like `eachline(filename)`, a general fix comes
  separately.

## Open questions

1. Result type at the end of a chain: C, D1, D2 or a combination.
2. Should `readline(::AbstractCmd)` be added (first line, then close the output)?
3. Exit code under B or D2: drop it, or return output and code together?
4. `IO` as input (send the contents of a stream) is undecided.
5. Afterwards: drop the commit with this file, write the PR 2 text for the chosen design,
   push to a branch with a final name, and open PR 2 with "Depends on #65909".

## Working notes

- Build (8 jobs because of limited RAM):
  `nice -n 19 make -C <repo> BUILD_TESTING=0 -j8`. New exported names need a full build,
  Revise is not enough.
- Tests: `usr/bin/julia --startup-file=no test/runtests.jl spawn read`. The Sockets
  broadcast test times out with a VPN interface (`tun0`), which is unrelated.
- Doctests: `make -C doc doctest=true`.
- Commit messages: "component: summary", prose body that argues the design choices,
  trailer `Assisted-by: GitHub Copilot (Claude Opus 5.5)`. A line that starts with `#` is
  dropped by git as a comment.
