------------------------------ MODULE CodeSteps ------------------------------
\* Written by check.py --write-steps from the running code. Do not edit.
BuildSteps ==
    <<"TakeBuildLock",
      "ClaimData",
      "OpenMark",
      "FillMark",
      "ReleaseClaim",
      "OpenData",
      "FillData",
      "DigestData",
      "ReadBindings",
      "OpenSplit",
      "FillSplit",
      "OpenManifest",
      "FillManifest",
      "ReleaseBuildLock">>
RunSteps ==
    <<"HoldData",
      "NoteManifest",
      "ReadManifest",
      "NoteSplit",
      "CheckManifest",
      "ReadSplit",
      "ReadManifest",
      "ReadData",
      "ReadManifest",
      "ReadManifest",
      "ReadManifest",
      "ReadManifest",
      "ReadManifest",
      "ReadManifest",
      "ReadManifest",
      "ReadData",
      "ReadData",
      "ReadManifest",
      "ReadData",
      "ReadManifest",
      "CheckManifest",
      "CheckSplit",
      "WriteOutput",
      "ReleaseData">>
ChecksWriteTime == TRUE
=============================================================================
