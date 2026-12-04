/*
 * Copyright 2025 CloudWeGo Authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package compose

import (
	"context"
	"fmt"
	"sync"

	"github.com/cloudwego/eino/schema"
)

// NodeDegradation records that a graph node was served by a declared fallback
// instead of its real execution result. It is persisted in the checkpoint so
// that a resumed run does not execute the same node (e.g. a retrieval path)
// a second time.
type NodeDegradation struct {
	// NodeKey is the graph node key whose execution failed and was degraded.
	NodeKey string
	// Reason is the error message that triggered the fallback.
	Reason string
}

type fallbackRegistryKey struct{}

// fallbackRegistry is the per-run record of nodes served by a fallback.
// It is safe for concurrent use because parallel node tasks settle concurrently
// through the task manager.
type fallbackRegistry struct {
	mu       sync.Mutex
	degraded map[string]*NodeDegradation
}

func newFallbackRegistry() *fallbackRegistry {
	return &fallbackRegistry{degraded: make(map[string]*NodeDegradation)}
}

func withFallbackRegistry(ctx context.Context, reg *fallbackRegistry) context.Context {
	return context.WithValue(ctx, fallbackRegistryKey{}, reg)
}

func fallbackRegistryFromCtx(ctx context.Context) *fallbackRegistry {
	reg, _ := ctx.Value(fallbackRegistryKey{}).(*fallbackRegistry)
	return reg
}

func (r *fallbackRegistry) mark(nodeKey string, cause error) *NodeDegradation {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	rec := &NodeDegradation{NodeKey: nodeKey}
	if cause != nil {
		rec.Reason = cause.Error()
	}
	r.degraded[nodeKey] = rec
	return rec
}

// restore seeds the registry from a checkpoint loaded for resume, so that
// degradations from the previous run are preserved when a new checkpoint is
// written.
func (r *fallbackRegistry) restore(records map[string]*NodeDegradation) {
	if r == nil || len(records) == 0 {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for key, rec := range records {
		if rec == nil {
			rec = &NodeDegradation{NodeKey: key}
		}
		if rec.NodeKey == "" {
			rec.NodeKey = key
		}
		r.degraded[key] = rec
	}
}

// snapshot returns a deep-ish copy of the records suitable for checkpoint
// persistence and for callers that must not mutate the registry.
func (r *fallbackRegistry) snapshot() map[string]*NodeDegradation {
	if r == nil || len(r.degraded) == 0 {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make(map[string]*NodeDegradation, len(r.degraded))
	for key, rec := range r.degraded {
		copied := *rec
		out[key] = &copied
	}
	return out
}

// GetDegradedNodes returns the node degradations recorded for the current
// graph run, keyed by node key. It is intended to be called from inside a node
// function with the context it received, so downstream logic (for example a
// prompt builder in a multi-recall QA graph) can learn that one parallel path
// was replaced by its declared substitute instead of silently missing.
//
// The returned map is empty when no node has been degraded in the current run
// or when the context is not part of a graph run.
func GetDegradedNodes(ctx context.Context) map[string]NodeDegradation {
	reg := fallbackRegistryFromCtx(ctx)
	snapshot := reg.snapshot()
	out := make(map[string]NodeDegradation, len(snapshot))
	for key, rec := range snapshot {
		out[key] = *rec
	}
	return out
}

// NodeFallback is a node-level degradable declaration.
//
// When a node finishes with an ordinary error that matches Match, the graph
// runtime does not wrap the error into a whole-graph failure. Instead it uses
// the declared substitute output as if the node had succeeded and dispatches
// it through the node's writeTo edges, so fan-in merges and downstream nodes
// keep executing. The degraded node key is recorded in the run state and
// persisted in checkpoints; on resume the node is not executed again.
//
// Shape rules for the substitute:
//
//   - In a non-streaming (Invoke) run, Output is used as the node output. A
//     nil Output is replaced with the node's typed zero value so fan-in type
//     checks keep the expected type.
//   - In a streaming run, a plain Output value is wrapped into a one-chunk
//     stream of the node's output chunk type. A streamReader (inside this
//     package) or a *schema.StreamReader[O] matching the node output is used
//     as-is. A nil substitute becomes a typed empty stream.
//   - When the node was added with WithOutputKey, the substitute is wrapped
//     with the same output key adaptation as a real result.
//
// Prefer a type-correct empty substitute (for example an empty
// []*schema.Document or an empty typed stream) over nil or an unrelated plain
// string: at a multi-way fan-in, mergeValues/mergeStream checks every path's
// type and a mismatched substitute fails earlier than the original node
// error. Writing no value at all is also unsafe: the pregel channel becomes
// ready from the remaining paths only, so the graph would answer without
// anyone knowing that a path was missing.
//
// Interrupt signals (including NewInterruptAndRerunErr and sub-graph
// interrupts) are never degraded; they keep their interrupt and resume
// semantics.
type NodeFallback struct {
	// Match selects which node errors are covered by this declaration. If
	// nil, every ordinary (non-interrupt) error is covered.
	Match func(err error) bool

	// Output is the substitute for the node's business output in a
	// non-streaming run, and the value wrapped into a stream in a streaming
	// run when StreamOutput is empty.
	Output any

	// StreamOutput is an optional streaming substitute. It may be a
	// streamReader or a *schema.StreamReader[O] whose chunk type matches the
	// node's output type. When empty, Output is adapted for streaming.
	StreamOutput any

	// Build optionally constructs the substitute from the settled error.
	// When non-nil it takes precedence over Output and StreamOutput. The
	// isStream argument reports whether the graph is running in streaming
	// mode; the returned value follows the same shape rules as Output.
	Build func(ctx context.Context, cause error, isStream bool) (any, error)
}

// matches reports whether the declaration covers cause.
func (f *NodeFallback) matches(cause error) bool {
	if f == nil || cause == nil {
		return false
	}
	if f.Match == nil {
		return true
	}
	return f.Match(cause)
}

// resolve builds the raw substitute and adapts it to the run mode and the
// node's effective output shape.
func (f *NodeFallback) resolve(ctx context.Context, cause error, isStream bool, action *composableRunnable, outputKey string) (any, error) {
	raw, err := f.buildRaw(ctx, cause, isStream)
	if err != nil {
		return nil, err
	}
	if isStream {
		return f.adaptStream(raw, action, outputKey), nil
	}
	return f.adaptInvoke(raw, action, outputKey), nil
}

func (f *NodeFallback) buildRaw(ctx context.Context, cause error, isStream bool) (any, error) {
	if f.Build != nil {
		value, err := f.Build(ctx, cause, isStream)
		if err != nil {
			return nil, fmt.Errorf("build node fallback output fail: %w", err)
		}
		return value, nil
	}
	if isStream && f.StreamOutput != nil {
		return f.StreamOutput, nil
	}
	return f.Output, nil
}

func (f *NodeFallback) adaptInvoke(raw any, action *composableRunnable, outputKey string) any {
	value := raw
	if outputKey == "" && value == nil && action != nil && action.genericHelper != nil && action.outputZeroValue != nil {
		// For a node without WithOutputKey the action output is the node's
		// business output type. Recreate its typed zero value (e.g. a non-nil
		// interface holding a nil []T) instead of an untyped nil, so fan-in
		// merge type checks see the expected type.
		// For output-keyed nodes the action's zero helper is map-typed; the
		// raw nil business output is wrapped by the key below instead.
		value = action.outputZeroValue()
	}
	if outputKey != "" {
		return map[string]any{outputKey: value}
	}
	return value
}

func (f *NodeFallback) adaptStream(raw any, action *composableRunnable, outputKey string) streamReader {
	var stream streamReader
	if candidate, ok := raw.(streamReader); ok {
		stream = candidate
	} else if action != nil && action.genericHelper != nil && action.outputStreamFromValue != nil {
		// Handles plain values (wrapped as one chunk of the node output type)
		// and *schema.StreamReader[O] of the node output type.
		stream = action.outputStreamFromValue(raw)
	} else if raw == nil && action != nil && action.genericHelper != nil && action.outputEmptyStream != nil {
		stream = action.outputEmptyStream()
	} else {
		// Last resort for nodes without a generic helper (e.g. passthrough):
		// preserve the value as an any-chunk stream rather than failing the
		// fan-in with an untyped nil.
		stream = packStreamReader(schema.StreamReaderFromArray[any]([]any{raw}))
	}
	if outputKey != "" {
		stream = stream.withKey(outputKey)
	}
	return stream
}

// WithNodeFallback attaches a node-level degradation declaration to the node
// being added. When the node fails with an error matched by fallback.Match
// (all ordinary errors when Match is nil), the graph continues with the
// declared substitute output dispatched through the node's writeTo edges
// instead of returning a whole-graph error.
//
// Example (a web retrieval path in a three-way recall fan-in):
//
//	graph.AddRetrieverNode("web_search", webRetriever,
//		compose.WithNodeFallback(&compose.NodeFallback{
//			Match: func(err error) bool { return errors.Is(err, context.DeadlineExceeded) },
//			Output: []*schema.Document{}, // type-correct empty substitute
//		}))
func WithNodeFallback(fallback *NodeFallback) GraphAddNodeOpt {
	return func(options *graphAddNodeOpts) {
		options.nodeOptions.fallback = fallback
	}
}

// WithNodeFallbackValue is a type-safe convenience for declaring a static
// substitute output. value's type should match the node's output type; it is
// adapted correctly for both Invoke and Stream runs. The optional match
// predicates select degradable errors; with no predicate every ordinary
// error is covered.
func WithNodeFallbackValue[O any](value O, match ...func(error) bool) GraphAddNodeOpt {
	var matcher func(error) bool
	if len(match) > 0 {
		matcher = match[0]
	}
	return WithNodeFallback(&NodeFallback{
		Match:  matcher,
		Output: value,
	})
}

// WithNodeFallbackFunc is a type-safe convenience for building the substitute
// from the settled node error. The returned value's type should match the
// node's output type. The optional match predicates select degradable errors;
// with no predicate every ordinary error is covered.
func WithNodeFallbackFunc[O any](build func(ctx context.Context, cause error) (O, error), match ...func(error) bool) GraphAddNodeOpt {
	var matcher func(error) bool
	if len(match) > 0 {
		matcher = match[0]
	}
	return WithNodeFallback(&NodeFallback{
		Match: matcher,
		Build: func(ctx context.Context, cause error, _ bool) (any, error) {
			return build(ctx, cause)
		},
	})
}
