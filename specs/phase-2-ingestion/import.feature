Feature: Durable document import and ingestion

  Background:
    Given the application database and content-addressed file store are initialized
    And no worker is running

  Scenario: Importing a new document queues durable work
    When a user imports "paper.txt" with text content
    Then a queued document and a queued ingestion job are returned with durable IDs
    And the original file is stored under its SHA-256 content hash
    And no parent sections or chunks exist yet

  Scenario: Importing exact duplicate content is idempotent
    When a user imports the same bytes twice under different filenames
    Then the second import returns the existing document and job
    And no duplicate document, job, or stored file is created

  Scenario: Unsafe filenames and unsupported extensions are rejected
    When a user imports "../evil.txt" or "evil.exe"
    Then the import fails with a validation error
    And no document, job, or temp file remains

  Scenario: The worker parses and chunks a Markdown paper
    Given a queued import of a Markdown file with two headings
    When the worker runs until idle
    Then the document status is "awaiting_indexing"
    And parent sections and retrieval chunks exist for both sections
    And the chunks carry no embedding model or index version yet
    And the document is not reported as ready or searchable

  Scenario: A multi-page PDF keeps verifiable page metadata
    Given a queued import of a three-page PDF
    When the worker runs until idle
    Then each chunk's page range lies within pages 1 to 3
    And the document page count is 3

  Scenario: Empty and malformed documents fail explicitly
    Given queued imports of an empty text file and a non-PDF ".pdf"
    When the worker runs until idle
    Then both documents and jobs are failed with actionable messages
    And neither document appears ready

  Scenario: An interrupted job is recovered after a crash
    Given a job leased by a worker whose lease has expired
    When a new worker starts
    Then the stale job is requeued with its attempt count incremented
    And the worker completes the document to "awaiting_indexing"

  Scenario: A job that exhausts its attempts stays failed
    Given a stale job already at the maximum attempt count
    When lease recovery runs
    Then the job remains failed and carries the recovery error
    And the document is never reported ready

  Scenario: Job leasing is exclusive
    Given one worker has claimed the only queued job
    When a second worker tries to claim work
    Then it receives nothing while the first lease is valid
    And only the owning worker may heartbeat or release the lease
