Feature: Durable embedding and versioned Qdrant indexing

  Background:
    Given a document parsed and parked at "awaiting_indexing"
    And embedding and Qdrant providers are available as test fakes

  Scenario: A parked document becomes ready only after verified indexing
    When the indexing worker runs
    Then the document is "ready" and its job "succeeded"
    And every chunk has exactly one point in the active collection
    And point payloads contain metadata only, never chunk text
    And the document and chunks carry the active embedding model and index version

  Scenario: Embedding failure never marks a document ready
    Given the embedder fails on a later batch
    When the indexing worker runs
    Then the document and job are "failed" with an actionable message
    And no points are trusted as complete
    When the failure is cleared and the job is retried
    Then the document becomes ready with no duplicate points

  Scenario: Partial Qdrant writes converge on retry
    Given an upsert fails after earlier batches succeeded
    When the job is retried
    Then the document becomes ready
    And the collection holds exactly one point per chunk

  Scenario: Configuration mismatch refuses to write into the active index
    Given an active index built with embedding model A
    When the configured model changes to B without a rebuild
    Then indexing refuses with a rebuild-required error
    And the active collection receives no new points

  Scenario: Provider outage defers indexing without failing documents
    Given Ollama is unreachable
    When the indexing worker runs
    Then the document stays "awaiting_indexing" with no lease held
    And when Ollama returns the next pass indexes it to ready

  Scenario: Initial activation is safe and idempotent
    Given no active index manifest exists
    When activation runs twice
    Then one versioned collection exists with payload indexes
    And the alias points to it atomically in both runs

  Scenario: Rebuild switches to a staging collection and keeps the old one
    Given ready documents under embedding model A
    When the operator changes the model to B and runs a rebuild
    Then a separate staging collection is built and count-validated
    And the alias switches only after validation
    And the old collection and retired manifest are retained
    And documents are restamped to the new index version

  Scenario: A failed rebuild leaves the previous index serving
    Given the embedder fails during the staging build
    When the rebuild runs
    Then the alias still points to the previous collection
    And the previous manifest is still active
    And maintenance mode is cleared

  Scenario: Rebuild refusing re-chunking changes
    Given the operator changed the child chunk size
    When a rebuild is requested
    Then it is refused as requiring re-chunking with no staging writes

  Scenario: Crash after the alias switch is reconciled
    Given a rebuild crashed after switching the alias but before SQLite activation
    When the worker starts and reconciles
    Then the staging manifest becomes active
    And documents are restamped and maintenance mode is cleared
