---------------------------- MODULE SharedDatasets ----------------------------
(* One dataset directory as the builds and runs of a machine's checkouts share  *)
(* it. A run is a training, a compare, an evaluation or a report.               *)
(*                                                                              *)
(* Files of <processed>/<id>:                                                   *)
(*   data      dataset.h5, with the lock HDF5 takes on it while it is open      *)
(*   split     split.json                                                       *)
(*   members   members.json: the matrices on each side of the split, by digest  *)
(*   manifest  manifest.json: the mark of an unfinished build, or the finished  *)
(*             dataset's description                                            *)
(*   build.lock, whose lock a build holds                                       *)
(*                                                                              *)
(* The ORDER of steps is not written here. CodeSteps.tla holds it, extracted    *)
(* from the running code by test_code_steps.py. This module gives each step its *)
(* effect. Every file is written in place, which takes two steps: it is emptied *)
(* when opened and whole when closed. A build's files are a function of its     *)
(* config, so equal configs give equal bytes, and a config stands for them.     *)
EXTENDS CodeSteps, Naturals, Sequences, FiniteSets

CONSTANTS
    BuildCount,      \* how many builds there are, at most 2
    RunCount,        \* how many runs there are, at most 2
    Configs,         \* the distinct configs builds can have
    DataLockHeeded   \* FALSE: opening dataset.h5 is never refused, as on a file
                     \* system without locks, or for zarr, which has no such file

VARIABLES
    makes,           \* build -> the config it builds
    status,          \* process -> "waiting" | "running" | "done" | "stopped" | "refused"
                     \*            | "vain": a run refused the dataset after it had read data
    at,              \* process -> number of steps finished
    buildLock,       \* the build holding build.lock, or "free"
    writer,          \* the build with dataset.h5 open for writing, or "free"
    readers,         \* the runs that hold dataset.h5 open for reading
    data, split,     \* the content of each file
    members,
    dataFrom,        \* the build that last emptied dataset.h5
    manifest,        \* kind, content, the data digest it names, and when it was written
    changed,         \* the builds that have changed a file
    digest, planned, \* build -> the data it digested; the split it planned
    noted, notedSplit, \* run -> the manifest and the split it started on
    readMembers,     \* run -> the members it last read
    there,           \* the runs that found a dataset.h5 when they started
    worked,          \* the runs that have read data
    used,            \* run -> every content it has read
    wrote            \* the runs that wrote their output

files   == <<data, split, members, dataFrom, manifest, changed>>
locks   == <<buildLock, writer, readers>>
building == <<digest, planned>>
running == <<noted, notedSplit, readMembers, there, worked, used, wrote>>
vars    == <<makes, status, at, files, locks, building, running>>

BuildOrder == SubSeq(<<"b1", "b2">>, 1, BuildCount)
RunOrder   == SubSeq(<<"r1", "r2">>, 1, RunCount)
Range(s)   == {s[i] : i \in 1..Len(s)}
Builds     == Range(BuildOrder)
Runs       == Range(RunOrder)
Processes  == Builds \cup Runs

Missing  == [config |-> "none", whole |-> FALSE]
Whole(c) == [config |-> c, whole |-> TRUE]
Torn(c)  == [config |-> c, whole |-> FALSE]
\* A manifest's kind: "none", "torn" (not JSON), "mark" or "finished".
Manifest(kind, content, names) ==
    [kind |-> kind, content |-> content, names |-> names, written |-> manifest.written + 1]
NoManifest == [kind |-> "none", content |-> Missing, names |-> Missing, written |-> 0]

StepsOf(p) == IF p \in Builds THEN BuildSteps ELSE RunSteps

\* The directory is empty, or holds a finished dataset. What killed builds leave is reached
\* from there. Configs are interchangeable, so that dataset, or else the first build, has "x".
Init ==
    /\ \E built \in BOOLEAN :
         /\ data = (IF built THEN Whole("x") ELSE Missing)
         /\ split = data
         /\ members = data
         /\ manifest = (IF built
                        THEN [kind |-> "finished", content |-> data, names |-> data, written |-> 0]
                        ELSE NoManifest)
         /\ makes \in {m \in [Builds -> Configs] : built \/ m[BuildOrder[1]] = "x"}
    /\ status = [p \in Processes |-> "waiting"]
    /\ at = [p \in Processes |-> 0]
    /\ buildLock = "free" /\ writer = "free" /\ readers = {}
    /\ dataFrom = "nobody" /\ changed = {}
    /\ digest = [b \in Builds |-> Missing]
    /\ planned = [b \in Builds |-> Missing]
    /\ noted = [r \in Runs |-> NoManifest]
    /\ notedSplit = [r \in Runs |-> Missing]
    /\ readMembers = [r \in Runs |-> Missing]
    /\ there = {} /\ worked = {} /\ wrote = {}
    /\ used = [r \in Runs |-> {}]

-----------------------------------------------------------------------------
(* Starting and ending                                                         *)

InOrder(p, order) ==
    \A i \in 2..Len(order) : order[i] = p => status[order[i-1]] # "waiting"

Start(p) ==
    /\ status[p] = "waiting"
    /\ InOrder(p, BuildOrder) /\ InOrder(p, RunOrder)
    /\ status' = [status EXCEPT ![p] = "running"]
    /\ there' = IF p \in Runs /\ data # Missing THEN there \cup {p} ELSE there
    /\ UNCHANGED <<makes, at, files, locks, building, noted, notedSplit, readMembers,
                   worked, used, wrote>>

\* However a process ends, the operating system lets go of its locks.
Ends(p, how) ==
    /\ status' = [status EXCEPT ![p] = how]
    /\ buildLock' = IF buildLock = p THEN "free" ELSE buildLock
    /\ writer' = IF writer = p THEN "free" ELSE writer
    /\ readers' = readers \ {p}
    /\ UNCHANGED at

\* A run finds the dataset unfinished, changed or damaged.
Refuses(r) == Ends(r, IF r \in worked THEN "vain" ELSE "stopped")

\* The process is killed, or a file operation fails, between any two steps.
Killed(p) ==
    /\ status[p] = "running"
    /\ Ends(p, "stopped")
    /\ UNCHANGED <<makes, files, building, running>>

\* Process p's next step is `name`; it moves past it and ends after its last step.
Does(p, name) ==
    /\ status[p] = "running"
    /\ at[p] < Len(StepsOf(p))
    /\ StepsOf(p)[at[p] + 1] = name
Moves(p) ==
    /\ at' = [at EXCEPT ![p] = @ + 1]
    /\ status' = [status EXCEPT ![p] = IF at[p] + 1 = Len(StepsOf(p)) THEN "done" ELSE @]
Advance(p) == Moves(p) /\ UNCHANGED locks

\* Opening dataset.h5 is refused while another process has it open for writing, and opening
\* it for writing also while another has it open for reading.
ReadRefused(p) == DataLockHeeded /\ writer \notin {"free", p}
WriteRefused(p) == DataLockHeeded /\ (writer \notin {"free", p} \/ readers \ {p} # {})

-----------------------------------------------------------------------------
(* Building: generate_dataset                                                  *)

\* lock_build: a refusal is DatasetInUseError.
TakeBuildLock(b) ==
    /\ Does(b, "TakeBuildLock")
    /\ IF buildLock = "free"
       THEN Moves(b) /\ buildLock' = b /\ UNCHANGED <<writer, readers>>
       ELSE Ends(b, "refused")
    /\ UNCHANGED <<makes, files, building, running>>

ReleaseBuildLock(b) ==
    /\ Does(b, "ReleaseBuildLock") /\ Moves(b)
    /\ buildLock' = IF buildLock = b THEN "free" ELSE buildLock
    /\ UNCHANGED <<makes, files, writer, readers, building, running>>

\* claim_from_readers: a refusal is DatasetInUseError. A missing file is not claimed, and one
\* that is not whole may or may not open. A whole file that does not open for any other reason
\* ends the build with nothing changed, which is what being killed here does.
ClaimData(b) ==
    /\ Does(b, "ClaimData")
    /\ IF data # Missing /\ WriteRefused(b)
       THEN Ends(b, "refused")
       ELSE /\ Moves(b)
            /\ \/ data # Missing /\ writer' = b
               \/ ~data.whole /\ UNCHANGED writer
            /\ UNCHANGED <<buildLock, readers>>
    /\ UNCHANGED <<makes, files, building, running>>

ReleaseClaim(b) ==
    /\ Does(b, "ReleaseClaim") /\ Moves(b)
    /\ writer' = IF writer = b THEN "free" ELSE writer
    /\ UNCHANGED <<makes, files, buildLock, readers, building, running>>

WriteManifest(b) ==
    /\ \/ (Does(b, "OpenMark") \/ Does(b, "OpenManifest"))
          /\ manifest' = Manifest("torn", Missing, Missing)
       \/ Does(b, "FillMark") /\ manifest' = Manifest("mark", Missing, Missing)
       \/ Does(b, "FillManifest") /\ manifest' = Manifest("finished", Whole(makes[b]), digest[b])
    /\ Advance(b)
    /\ changed' = changed \cup {b}
    /\ UNCHANGED <<makes, data, split, members, dataFrom, building, running>>

\* HDF5 empties the file before it asks for the lock, so also when it is refused.
OpenData(b) ==
    /\ Does(b, "OpenData")
    /\ data' = Torn(makes[b]) /\ dataFrom' = b
    /\ changed' = changed \cup {b}
    /\ IF WriteRefused(b)
       THEN Ends(b, "stopped")
       ELSE Moves(b) /\ writer' = b /\ UNCHANGED <<buildLock, readers>>
    /\ UNCHANGED <<makes, split, members, manifest, building, running>>

\* What two builds wrote into one file is no dataset.
FillData(b) ==
    /\ Does(b, "FillData") /\ Moves(b)
    /\ data' = IF dataFrom = b THEN Whole(makes[b]) ELSE Torn(makes[b])
    /\ writer' = IF writer = b THEN "free" ELSE writer
    /\ UNCHANGED <<makes, split, members, dataFrom, manifest, changed, buildLock, readers, building, running>>

DigestData(b) ==
    /\ Does(b, "DigestData") /\ Advance(b)
    /\ digest' = [digest EXCEPT ![b] = data]
    /\ UNCHANGED <<makes, files, planned, running>>

\* The split is planned from the matrix bindings the data holds.
ReadBindings(b) ==
    /\ Does(b, "ReadBindings")
    /\ IF ReadRefused(b)
       THEN Ends(b, "stopped") /\ UNCHANGED planned
       ELSE Advance(b) /\ planned' = [planned EXCEPT ![b] = data]
    /\ UNCHANGED <<makes, files, digest, running>>

WriteSplit(b) ==
    /\ \/ Does(b, "OpenSplit") /\ split' = Torn(makes[b])
       \/ Does(b, "FillSplit") /\ split' = planned[b]
    /\ Advance(b)
    /\ changed' = changed \cup {b}
    /\ UNCHANGED <<makes, data, members, dataFrom, manifest, building, running>>

\* The members are those of the split the build planned.
WriteMembers(b) ==
    /\ \/ Does(b, "OpenMembers") /\ members' = Torn(makes[b])
       \/ Does(b, "FillMembers") /\ members' = planned[b]
    /\ Advance(b)
    /\ changed' = changed \cup {b}
    /\ UNCHANGED <<makes, data, split, dataFrom, manifest, building, running>>

-----------------------------------------------------------------------------
(* Running: hold_datasets, what the run reads, and its check                   *)

Uses(r, content) == used' = [used EXCEPT ![r] = @ \cup {content}]

\* A file that is not there is not held, and one that is not whole may not open.
HoldData(r) ==
    /\ Does(r, "HoldData")
    /\ IF data # Missing /\ ReadRefused(r)
       THEN Ends(r, "refused")
       ELSE \/ /\ Moves(r)
               /\ readers' = IF data # Missing THEN readers \cup {r} ELSE readers
               /\ UNCHANGED <<buildLock, writer>>
            \/ data # Missing /\ ~data.whole /\ Ends(r, "stopped")
    /\ UNCHANGED <<makes, files, building, running>>

ReleaseData(r) ==
    /\ Does(r, "ReleaseData") /\ Moves(r)
    /\ readers' = readers \ {r}
    /\ UNCHANGED <<makes, files, buildLock, writer, building, running>>

\* When the file was written and its digest.
NoteManifest(r) ==
    /\ Does(r, "NoteManifest")
    /\ IF manifest.kind = "none"
       THEN Ends(r, "stopped") /\ UNCHANGED noted
       ELSE Advance(r) /\ noted' = [noted EXCEPT ![r] = manifest]
    /\ UNCHANGED <<makes, files, building, notedSplit, readMembers, there, worked, used, wrote>>

\* The split's digest goes into the run's output, so noting it uses it.
NoteSplit(r) ==
    /\ Does(r, "NoteSplit")
    /\ IF split = Missing
       THEN Ends(r, "stopped") /\ UNCHANGED <<notedSplit, used>>
       ELSE Advance(r) /\ notedSplit' = [notedSplit EXCEPT ![r] = split] /\ Uses(r, split)
    /\ UNCHANGED <<makes, files, building, noted, readMembers, there, worked, wrote>>

\* Only a finished build's manifest is accepted (DatasetGenerationIncompleteError otherwise).
ReadManifest(r) ==
    /\ Does(r, "ReadManifest")
    /\ IF manifest.kind = "finished"
       THEN Advance(r) /\ Uses(r, manifest.names)
       ELSE Refuses(r) /\ UNCHANGED used
    /\ UNCHANGED <<makes, files, building, noted, notedSplit, readMembers, there, worked, wrote>>

ReadSplit(r) ==
    /\ Does(r, "ReadSplit")
    /\ IF split.whole
       THEN Advance(r) /\ Uses(r, split)
       ELSE Refuses(r) /\ UNCHANGED used
    /\ UNCHANGED <<makes, files, building, noted, notedSplit, readMembers, there, worked, wrote>>

ReadMembers(r) ==
    /\ Does(r, "ReadMembers")
    /\ IF members.whole
       THEN Advance(r) /\ Uses(r, members) /\ readMembers' = [readMembers EXCEPT ![r] = members]
       ELSE Refuses(r) /\ UNCHANGED <<used, readMembers>>
    /\ UNCHANGED <<makes, files, building, noted, notedSplit, there, worked, wrote>>

\* The members name the split they describe by its digest (StaleMatrixMembersError otherwise).
\* Only that digest is compared, so the split is not used here.
CheckMembers(r) ==
    /\ Does(r, "CheckMembers")
    /\ IF split = readMembers[r] THEN Advance(r) ELSE Refuses(r)
    /\ UNCHANGED <<makes, files, building, running>>

\* A file that is not whole may fail to open, or give wrong numbers.
ReadData(r) ==
    /\ Does(r, "ReadData")
    /\ \/ /\ data # Missing /\ ~ReadRefused(r)
          /\ Advance(r) /\ Uses(r, data) /\ worked' = worked \cup {r}
       \/ (~data.whole \/ ReadRefused(r)) /\ Refuses(r) /\ UNCHANGED <<used, worked>>
    /\ UNCHANGED <<makes, files, building, noted, notedSplit, readMembers, there, wrote>>

\* At the start of a run (DatasetInUseError) and before it writes (DatasetChangedError).
Check(r) ==
    LET same == IF ChecksWriteTime
                THEN manifest = noted[r]
                ELSE [manifest EXCEPT !.written = 0] = [noted[r] EXCEPT !.written = 0]
    IN  /\ \/ Does(r, "CheckManifest") /\ (IF same THEN Advance(r) ELSE Refuses(r))
           \/ Does(r, "CheckSplit")
              /\ (IF split = notedSplit[r] THEN Advance(r) ELSE Refuses(r))
        /\ UNCHANGED <<makes, files, building, running>>

WriteOutput(r) ==
    /\ Does(r, "WriteOutput") /\ Advance(r)
    /\ wrote' = wrote \cup {r}
    /\ UNCHANGED <<makes, files, building, noted, notedSplit, readMembers, there, worked, used>>

-----------------------------------------------------------------------------
AllEnded == /\ \A p \in Processes : status[p] \notin {"waiting", "running"}
            /\ UNCHANGED vars

Next ==
    \/ \E p \in Processes : Start(p) \/ Killed(p)
    \/ \E b \in Builds :
         \/ TakeBuildLock(b) \/ ReleaseBuildLock(b) \/ ClaimData(b) \/ ReleaseClaim(b)
         \/ WriteManifest(b) \/ OpenData(b) \/ FillData(b) \/ DigestData(b)
         \/ ReadBindings(b) \/ WriteSplit(b) \/ WriteMembers(b)
    \/ \E r \in Runs :
         \/ HoldData(r) \/ ReleaseData(r) \/ NoteManifest(r) \/ NoteSplit(r)
         \/ ReadManifest(r) \/ ReadSplit(r) \/ ReadMembers(r) \/ CheckMembers(r)
         \/ ReadData(r) \/ Check(r) \/ WriteOutput(r)
    \/ AllEnded

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* The promises                                                                *)

\* A dataset whose manifest says it is finished is whole, and all of it is of one build.
FinishedDatasetIsOneBuild ==
    manifest.kind = "finished" =>
        /\ manifest.content.whole
        /\ data = manifest.content /\ split = manifest.content /\ members = manifest.content
        /\ manifest.names = manifest.content

\* Whatever a run read before it wrote its output was one whole dataset.
OutputIsOfOneDataset ==
    \A r \in wrote : \E c \in Configs : used[r] = {Whole(c)}

\* A build refused because the dataset is in use has changed nothing.
RefusedBuildChangedNothing ==
    \A b \in Builds : status[b] = "refused" => b \notin changed

\* A run that has begun to read data is not stopped by a build: it keeps the dataset to its end.
\* A run that started before there was any dataset.h5 had none to hold.
NoRunWorksInVain ==
    \A r \in there : status[r] # "vain"
=============================================================================
