Feature: Hybrid retrieval with parent-aware evidence

  Background:
    Given ready documents indexed in the active index version
    And dense vectors and FTS5 lexical index are available as test doubles
    And retrieval never requires a generation model

  Scenario: Hybrid search returns mapped, labelled evidence
    When the client searches for a term present in a ready document
    Then evidence items are labelled E1, E2, ... in fused order
    And each item maps its label to a durable chunk_id and document_id
    And each item carries page/section metadata from its chunk record
    And diagnostics report dense and lexical candidate counts

  Scenario: Parent text is expanded once per response
    Given two retrieved chunks share one parent section
    When evidence is built
    Then exactly one item carries the parent text
    And later siblings carry their child text and reference the parent item's label

  Scenario: Source filters apply to both legs and cannot be bypassed
    Given documents with different origins are indexed
    When the client searches with an origin filter
    Then only evidence of that origin is returned
    And when document_ids names an unknown document the result is empty, never all documents
    And an empty document_ids list is a validation error

  Scenario: Non-ready documents never yield evidence
    Given a parsed but not-yet-indexed document contains the query term
    And a point for its chunk exists in the active collection
    When the client searches
    Then no evidence item belongs to the non-ready document

  Scenario: Dense outage degrades explicitly, lexical still serves
    Given the vector index is unavailable
    When the client searches for a term present in chunk text
    Then the response is successful with degraded=true and a dense_error
    And lexical evidence is still returned

  Scenario: Stale alias refuses dense search instead of querying it
    Given the collection alias points away from the active collection
    When the client searches
    Then the request fails with code index_unavailable

  Scenario: Unsafe query text is literal, never FTS5 syntax
    When the client searches for text containing quotes, colons, parentheses, AND/OR/NEAR or "*"
    Then the search succeeds or returns structured errors
    And no MATCH injection or unexpected database error occurs

  Scenario: Evidence budget is never silently exceeded
    Given a small evidence token budget
    When retrieved evidence exceeds it
    Then only whole items within budget are returned, or the first item is truncated on a token boundary and marked truncated
    And the response records the truncation

  Scenario: No matches is an honest empty result
    When the client searches with a scope that matches nothing
    Then the response succeeds with count 0 and no fabricated answer
