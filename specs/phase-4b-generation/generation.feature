Feature: Grounded streaming answers with validated citations

  Background:
    Given ready documents indexed in the active index version
    And a generation model may or may not be configured
    And retrieval and generation providers are available as test fakes

  Scenario: A question streams a grounded answer with validated citations
    Given the exact configured model is available
    When the client posts a question to a chat stream
    Then status "accepted" and an evidence event arrive first
    And answer tokens stream in exact provider order
    And exactly one "done" event ends the stream
    And only citations from the supplied evidence are persisted
    And the assistant message is stored completed with the model used

  Scenario: No evidence never calls the model
    Given retrieval succeeds with no evidence for the scope
    When the client streams a question
    Then the generator is not called
    And the exact insufficient-evidence sentence is persisted completed
    And the citation list is empty

  Scenario: Missing generation configuration blocks only generation
    Given RAG_LLM_MODEL is not set
    When the client tries to stream an answer
    Then the request fails pre-stream with generation_not_configured
    And search, import, and health still work

  Scenario: Invalid citation labels never become sources
    Given the model cites a supplied label and an invented one
    When the answer completes
    Then only the supplied label is persisted as a citation
    And the invented label is reported in invalid_labels and warnings
    And the raw answer text is not rewritten

  Scenario: Provider failure mid-stream persists partial output as failed
    Given the provider fails after some tokens
    When the stream ends
    Then an SSE error event is emitted and no done event follows
    And the partial text is persisted with status failed

  Scenario: Cancellation between tokens persists partial output as cancelled
    Given a generation is streaming gated tokens
    When the client cancels the request
    Then the partial text is persisted with status cancelled
    And no done event is emitted
    And the provider stream is closed

  Scenario: Client retry with the same client_request_id is idempotent
    Given a completed answer exists for a client_request_id
    When the client repeats the identical stream request
    Then the completed answer is replayed without calling the model
    And no duplicate user or assistant messages are created
    And reusing the key with a different query is rejected with a conflict

  Scenario: Degraded retrieval is disclosed, not hidden
    Given the dense leg is unavailable but lexical evidence exists
    When an answer is generated
    Then the done event reports degraded_retrieval with warnings
    And the answer is never described as full hybrid retrieval

  Scenario: Crash leftovers are interrupted, never completed
    Given a generation request still marked running at startup
    When the backend starts
    Then the request is reconciled to interrupted
    And no assistant answer is marked completed for it

  Scenario: Evidence inspection serves ready chunks only
    Given a chunk of a ready document
    When the client requests its evidence detail
    Then child text, bounded parent text, and backend metadata are returned
    And chunks of non-ready documents return 404 without file paths
