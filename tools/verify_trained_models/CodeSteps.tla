------------------------------ MODULE CodeSteps ------------------------------
\* Written by check.py --write-steps from the running code. Do not edit.
TrainSteps ==
    <<"RemoveRecord",
      "OpenCheckpoint",
      "FillCheckpoint",
      "HashSource",
      "LookUpArchive",
      "OpenArchivePartial",
      "FillArchivePartialFromSource",
      "RenameArchive",
      "WriteRecord">>
CompareSteps ==
    <<"ReadRecord",
      "CheckCheckpoint",
      "CheckArchived",
      "ReadRecord",
      "LoadArchived",
      "WriteResult">>
SharedPartialName == FALSE
=============================================================================
