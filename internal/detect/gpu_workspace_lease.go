//go:build !js

package detect

import "sync"

// gpuWorkspaceLease is the cached workspace's one-owner lease. A stream keeps
// its session, and with it the lease and its recorded level batches, from one
// frame to the next. Parking marks such a holder idle between frames, so
// another automatic decode closes it instead of waiting for a frame that, on
// the same goroutine, would never come.
type gpuWorkspaceLease struct {
	mu sync.Mutex

	// stateMu orders parking against acquisition: a holder never parks unseen
	// by a decode already waiting, and a parked holder is either claimed back
	// or evicted, never both.
	stateMu sync.Mutex
	waiting int
	parked  *GPUDecodeSession
}

// acquire takes the lease, evicting a parked holder first.
func (lease *gpuWorkspaceLease) acquire() {
	lease.stateMu.Lock()
	lease.waiting++
	evicted := lease.parked
	lease.parked = nil
	started := false
	if evicted != nil {
		// Closing starts under stateMu, so a holder claiming itself back after
		// this point finds its session closed rather than live.
		_, started = evicted.startClose()
	}
	lease.stateMu.Unlock()
	if started {
		evicted.finishClose()
	}
	lease.mu.Lock()
	lease.stateMu.Lock()
	lease.waiting--
	lease.stateMu.Unlock()
}

// park records session as idle and reports true, or reports false when a
// decode is already waiting, in which case the holder must release instead.
func (lease *gpuWorkspaceLease) park(session *GPUDecodeSession) bool {
	lease.stateMu.Lock()
	defer lease.stateMu.Unlock()
	if lease.waiting > 0 {
		return false
	}
	lease.parked = session
	return true
}

// claim takes session back from the parked slot if it is still there.
func (lease *gpuWorkspaceLease) claim(session *GPUDecodeSession) {
	lease.stateMu.Lock()
	if lease.parked == session {
		lease.parked = nil
	}
	lease.stateMu.Unlock()
}

// newSession returns an automatic session over workspace that holds the
// lease until it closes.
func (lease *gpuWorkspaceLease) newSession(workspace *gpuDecodeWorkspace) *GPUDecodeSession {
	session := &GPUDecodeSession{workspace: workspace, retireAsync: true, lease: lease}
	session.release = func() error {
		lease.claim(session)
		lease.mu.Unlock()
		return nil
	}
	return session
}

// Park marks an automatic session idle between a stream's frames. It keeps
// the workspace and every recorded level batch for the next frame, which takes
// them back with ReplaceBase, unless another automatic decode needs the
// workspace first: that decode closes the parked session instead of waiting
// on it, and the stream's ReplaceBase then fails so it opens a new session. A
// decode already waiting when Park is called closes the session here. A
// borrowed-device session holds no shared lease, and Park leaves it alone.
func (session *GPUDecodeSession) Park() {
	if session == nil || session.lease == nil || session.closing.Load() {
		return
	}
	if !session.lease.park(session) {
		_ = session.Close()
	}
}

// Resume takes a parked session back for the frame whose image it still
// holds, which then needs no second upload, and reports false once another
// decode has closed it.
func (session *GPUDecodeSession) Resume() bool {
	session.unpark()
	return !session.closing.Load()
}

// unpark takes an automatic session back from the parked slot. Whether it was
// evicted meanwhile is the closing check every operation makes on entry.
func (session *GPUDecodeSession) unpark() {
	if session != nil && session.lease != nil {
		session.lease.claim(session)
	}
}
