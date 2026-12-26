---------------------------- MODULE TrainedModels ----------------------------
(* One assignment's trained model as its train and compare runs share it.     *)
(*                                                                            *)
(* Files (src/neuralls/platform/storage/trained_model.py):                    *)
(*   ckpt     <output>/models/<case>/<config>/<assignment>/model.ckpt         *)
(*            one per machine: every checkout's runs share it                 *)
(*   archive  <archive>/<md5>.ckpt, one per machine                           *)
(*   partial  <archive>/<md5>.ckpt.<run's own id>.partial, one per copy       *)
(*   record   <checkout>/fits/<case>/<config>/<assignment>.toml               *)
(*                                                                            *)
(* The ORDER of steps is not written here. CodeSteps.tla holds it, extracted  *)
(* from the running code by test_code_steps.py. This module gives each step   *)
(* its effect. One step here is one file operation in the code; copying bytes *)
(* takes two (the file is emptied when opened, whole when the copy ends).     *)
(* A file's md5 is modelled as its content: equal md5, equal bytes.           *)
EXTENDS CodeSteps, Naturals, Sequences, FiniteSets

CONSTANTS
    TrainerCount,   \* how many training runs there are, at most 3
    ComparerCount,  \* how many compare runs there are, at most 3
    Checkouts,      \* git checkouts (worktrees) on one machine
    Models,         \* the distinct checkpoints trainings can produce
    LockScope       \* "machine": conflicting runs never overlap anywhere;
                    \* "checkout": only runs of one checkout never overlap,
                    \*             which is what DVC's stage lock gives;
                    \* "none": any runs overlap, as `neuralls train` and
                    \*         `neuralls compare` run by hand may

VARIABLES
    home,           \* run -> its checkout
    makes,          \* training run -> the model it produced
    status,         \* run -> "waiting" | "running" | "done" | "stopped"
    at,             \* run -> number of steps finished
    ckpt, ckptFrom, \* model.ckpt, and the checkout that last wrote it
    archive,        \* md5 -> archived content
    partial,        \* staging name -> its content
    handle,         \* training run -> which file its open archive copy is now
    hash,           \* training run -> the md5 it computed
    record,         \* checkout -> its fit record
    named,          \* compare run -> the md5 its result records
    ran             \* compare run -> the content it loaded

vars == <<home, makes, status, at, ckpt, ckptFrom, archive, partial, handle,
          hash, record, named, ran>>

TrainerOrder  == SubSeq(<<"t1", "t2", "t3">>, 1, TrainerCount)
ComparerOrder == SubSeq(<<"c1", "c2", "c3">>, 1, ComparerCount)
Range(s)  == {s[i] : i \in 1..Len(s)}
Trainers  == Range(TrainerOrder)
Comparers == Range(ComparerOrder)
Runs     == Trainers \cup Comparers
Content  == [model : Models, whole : BOOLEAN]
Nothing  == [model |-> "none", whole |-> FALSE]
Whole(m) == [model |-> m, whole |-> TRUE]
Torn(m)  == [model |-> m, whole |-> FALSE]
NoRecord == [names |-> Nothing, by |-> "nobody"]

StepsOf(r) == IF r \in Trainers THEN TrainSteps ELSE CompareSteps
\* The staging file's name: shared by all runs archiving one md5, or a run's own.
Staging(t) == IF SharedPartialName THEN <<hash[t], "shared">> ELSE <<hash[t], t>>
StagingNames == (Content \cup {Nothing}) \X (Trainers \cup {"shared"})

\* Runs, checkouts and models are interchangeable, so one representative of each set of
\* renamings is enough: the first training is in "main" and makes "m1", and runs of a kind
\* start in their listed order (Start). Which run ENDS or is killed first stays free.
Init ==
    /\ home \in {h \in [Runs -> Checkouts] : h[TrainerOrder[1]] = "main"}
    /\ makes \in {m \in [Trainers -> Models] : m[TrainerOrder[1]] = "m1"}
    /\ status = [r \in Runs |-> "waiting"]
    /\ at = [r \in Runs |-> 0]
    /\ ckpt = Nothing /\ ckptFrom = "nobody"
    /\ archive = [c \in Content \cup {Nothing} |-> Nothing]
    /\ partial = [n \in StagingNames |-> Nothing]
    /\ handle = [t \in Trainers |-> "closed"]
    /\ hash = [t \in Trainers |-> Nothing]
    /\ record = [c \in Checkouts |-> NoRecord]
    /\ named = [c \in Comparers |-> Nothing]
    /\ ran = [c \in Comparers |-> Nothing]

-----------------------------------------------------------------------------
(* Starting and stopping                                                      *)

\* A training run writes what every other run reads or writes; compares only read.
Conflict(r, s) ==
    /\ r # s
    /\ r \in Trainers \/ s \in Trainers
    /\ \/ LockScope = "machine"
       \/ LockScope = "checkout" /\ home[r] = home[s]

InOrder(r, order) ==
    \A i \in 2..Len(order) : order[i] = r => status[order[i-1]] # "waiting"

Start(r) ==
    /\ status[r] = "waiting"
    /\ InOrder(r, TrainerOrder) /\ InOrder(r, ComparerOrder)
    /\ \A s \in Runs : status[s] = "running" => ~Conflict(r, s)
    /\ status' = [status EXCEPT ![r] = "running"]
    /\ UNCHANGED <<home, makes, at, ckpt, ckptFrom, archive, partial, handle,
                   hash, record, named, ran>>

\* The process is killed, or a file operation fails, between any two steps.
Killed(r) ==
    /\ status[r] = "running"
    /\ status' = [status EXCEPT ![r] = "stopped"]
    /\ UNCHANGED <<home, makes, at, ckpt, ckptFrom, archive, partial, handle,
                   hash, record, named, ran>>

\* Run r's next step is `name`; it moves past it and ends after its last step.
Does(r, name) ==
    /\ status[r] = "running"
    /\ at[r] < Len(StepsOf(r))
    /\ StepsOf(r)[at[r] + 1] = name
MoveTo(r, n) ==
    /\ at' = [at EXCEPT ![r] = n]
    /\ status' = [status EXCEPT ![r] = IF n = Len(StepsOf(r)) THEN "done" ELSE @]
Advance(r) == MoveTo(r, at[r] + 1)
\* The run raises at this step: a check refused, or a file was missing.
Refuse(r) ==
    /\ status' = [status EXCEPT ![r] = "stopped"]
    /\ UNCHANGED at

-----------------------------------------------------------------------------
(* Training: finalize_prepared_training                                       *)

RemoveRecord(t) ==
    /\ Does(t, "RemoveRecord") /\ Advance(t)
    /\ record' = [record EXCEPT ![home[t]] = NoRecord]
    /\ UNCHANGED <<home, makes, ckpt, ckptFrom, archive, partial, handle, hash, named, ran>>

WriteCheckpoint(t) ==
    /\ \/ Does(t, "OpenCheckpoint") /\ ckpt' = Torn(makes[t])
       \/ Does(t, "FillCheckpoint") /\ ckpt' = Whole(makes[t])
    /\ Advance(t)
    /\ ckptFrom' = home[t]
    /\ UNCHANGED <<home, makes, archive, partial, handle, hash, record, named, ran>>

Hash(t) ==
    /\ \/ Does(t, "HashCheckpoint") /\ hash' = [hash EXCEPT ![t] = ckpt]
       \/ Does(t, "HashSource") /\ hash' = [hash EXCEPT ![t] = Whole(makes[t])]
    /\ Advance(t)
    /\ UNCHANGED <<home, makes, ckpt, ckptFrom, archive, partial, handle, record, named, ran>>

ArchiveEnd == {"RenameArchive", "FillArchiveInPlaceFromCheckpoint", "FillArchiveInPlaceFromSource"}
\* `if archived.exists(): return`: the rest of the archiving is skipped.
LookUpArchive(t) ==
    /\ Does(t, "LookUpArchive")
    /\ IF archive[hash[t]] = Nothing
       THEN Advance(t)
       ELSE MoveTo(t, CHOOSE n \in at[t]+1..Len(TrainSteps) :
                /\ TrainSteps[n] \in ArchiveEnd
                /\ \A k \in at[t]+1..n-1 : TrainSteps[k] \notin ArchiveEnd)
    /\ UNCHANGED <<home, makes, ckpt, ckptFrom, archive, partial, handle, hash, record, named, ran>>

\* Opening for writing empties the file. Two runs with one staging name share the file.
OpenArchive(t) ==
    /\ \/ /\ Does(t, "OpenArchivePartial")
          /\ partial' = [partial EXCEPT ![Staging(t)] = Torn(hash[t].model)]
          /\ handle' = [handle EXCEPT ![t] = "partial"]
          /\ UNCHANGED archive
       \/ /\ Does(t, "OpenArchiveInPlace")
          /\ archive' = [archive EXCEPT ![hash[t]] = Torn(hash[t].model)]
          /\ handle' = [handle EXCEPT ![t] = "archive"]
          /\ UNCHANGED partial
    /\ Advance(t)
    /\ UNCHANGED <<home, makes, ckpt, ckptFrom, hash, record, named, ran>>

\* The bytes go to whichever file the open handle is by now.
FillArchive(t) ==
    LET bytes == IF Does(t, "FillArchivePartialFromSource") \/ Does(t, "FillArchiveInPlaceFromSource")
                 THEN Whole(makes[t]) ELSE ckpt
    IN  /\ \/ Does(t, "FillArchivePartialFromCheckpoint")
           \/ Does(t, "FillArchivePartialFromSource")
           \/ Does(t, "FillArchiveInPlaceFromCheckpoint")
           \/ Does(t, "FillArchiveInPlaceFromSource")
        /\ IF handle[t] = "partial"
           THEN /\ partial' = [partial EXCEPT ![Staging(t)] = bytes]
                /\ UNCHANGED archive
           ELSE /\ archive' = [archive EXCEPT ![hash[t]] = bytes]
                /\ UNCHANGED partial
        /\ handle' = [handle EXCEPT ![t] = "closed"]
        /\ Advance(t)
        /\ UNCHANGED <<home, makes, ckpt, ckptFrom, hash, record, named, ran>>

\* os.replace: the staging file becomes the archived one, open handles included.
RenameArchive(t) ==
    /\ Does(t, "RenameArchive")
    /\ IF partial[Staging(t)] = Nothing
       THEN Refuse(t) /\ UNCHANGED <<archive, partial, handle>>
       ELSE /\ archive' = [archive EXCEPT ![hash[t]] = partial[Staging(t)]]
            /\ partial' = [partial EXCEPT ![Staging(t)] = Nothing]
            /\ handle' = [u \in Trainers |->
                 IF handle[u] = "partial" /\ Staging(u) = Staging(t) THEN "archive" ELSE handle[u]]
            /\ Advance(t)
    /\ UNCHANGED <<home, makes, ckpt, ckptFrom, hash, record, named, ran>>

\* write_checkout_text: staged beside the record and renamed, so one step.
WriteRecord(t) ==
    /\ Does(t, "WriteRecord") /\ Advance(t)
    /\ record' = [record EXCEPT ![home[t]] = [names |-> hash[t], by |-> t]]
    /\ UNCHANGED <<home, makes, ckpt, ckptFrom, archive, partial, handle, hash, named, ran>>

-----------------------------------------------------------------------------
(* Comparing: run_compare_unit                                                *)

ReadRecord(c) ==
    /\ Does(c, "ReadRecord")
    /\ IF record[home[c]] = NoRecord
       THEN Refuse(c) /\ UNCHANGED named
       ELSE Advance(c) /\ named' = [named EXCEPT ![c] = record[home[c]].names]
    /\ UNCHANGED <<home, makes, ckpt, ckptFrom, archive, partial, handle, hash, record, ran>>

\* require_current_model: refuse (OTHER_CHECKPOINT) unless the md5 is the record's.
\* It also refuses (NOT_ARCHIVED) unless the archive holds that md5.
CheckCheckpoint(c) ==
    /\ \/ /\ Does(c, "CheckCheckpoint")
          /\ IF ckpt = named[c] THEN Advance(c) ELSE Refuse(c)
       \/ /\ Does(c, "CheckArchived")
          /\ IF archive[named[c]] = named[c] THEN Advance(c) ELSE Refuse(c)
    /\ UNCHANGED <<home, makes, ckpt, ckptFrom, archive, partial, handle, hash, record, named, ran>>

\* A torn checkpoint does not load.
Load(c) ==
    LET content == IF Does(c, "LoadArchived") THEN archive[named[c]] ELSE ckpt
    IN  /\ Does(c, "LoadCheckpoint") \/ Does(c, "LoadArchived")
        /\ IF content.whole
           THEN Advance(c) /\ ran' = [ran EXCEPT ![c] = content]
           ELSE Refuse(c) /\ UNCHANGED ran
        /\ UNCHANGED <<home, makes, ckpt, ckptFrom, archive, partial, handle, hash, record, named>>

WriteResult(c) ==
    /\ Does(c, "WriteResult") /\ Advance(c)
    /\ UNCHANGED <<home, makes, ckpt, ckptFrom, archive, partial, handle, hash, record, named, ran>>

-----------------------------------------------------------------------------
AllEnded == /\ \A r \in Runs : status[r] \in {"done", "stopped"}
            /\ UNCHANGED vars

Next ==
    \/ \E r \in Runs : Start(r) \/ Killed(r)
    \/ \E t \in Trainers :
         \/ RemoveRecord(t) \/ WriteCheckpoint(t) \/ Hash(t) \/ LookUpArchive(t)
         \/ OpenArchive(t) \/ FillArchive(t) \/ RenameArchive(t) \/ WriteRecord(t)
    \/ \E c \in Comparers : ReadRecord(c) \/ CheckCheckpoint(c) \/ Load(c) \/ WriteResult(c)
    \/ AllEnded

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* The promises                                                               *)

\* A finished result records the md5 of the model that produced its numbers.
ResultNamesTheModelItRan ==
    \A c \in Comparers : status[c] = "done" => named[c] = ran[c]

\* A fit record names the checkpoint its own training made.
RecordNamesItsOwnTraining ==
    \A k \in Checkouts : record[k] # NoRecord => record[k].names = Whole(makes[record[k].by])

\* <md5>.ckpt holds the bytes of that md5.
ArchiveHoldsWhatItsNameSays ==
    \A c \in Content : archive[c] # Nothing => archive[c] = c

\* The model a fit record names can be found in the archive.
RecordedModelIsArchived ==
    \A k \in Checkouts : record[k] # NoRecord => archive[record[k].names] = record[k].names

\* A checkout's own training, finished or killed, never leaves its record beside another model.
OwnTrainingLeavesNoStaleRecord ==
    \A k \in Checkouts :
        (/\ record[k] # NoRecord
         /\ ckptFrom = k
         /\ \A t \in Trainers : home[t] = k => status[t] # "running")
        => ckpt = record[k].names
=============================================================================
