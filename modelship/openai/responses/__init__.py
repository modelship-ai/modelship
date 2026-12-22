"""The gateway's side of ``/v1/responses``: a request with its conversation resolved (``turn``), where its
conversation comes from (``history``), what runs it (``targets``), storing its record (``persistence``), the
WebSocket transport (``websocket``), background runs (``background``) and following their events
(``background_stream``), what the routes do with a stored response (``stored_responses``), and the errors raised
before anything runs (``errors``)."""
