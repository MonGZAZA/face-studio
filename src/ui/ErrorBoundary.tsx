/** Catches render errors (incl. failed lazy chunks) and offers a friendly way back. */
import { Component, type ErrorInfo, type ReactNode } from 'react';

interface Props { children: ReactNode; onReset(): void }
interface State { error: Error | null }

export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('Face Studio crashed:', error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <main className="fatal screen-enter" role="alert">
        <h1>Something went wrong</h1>
        <p>Sorry, that didn't work. Your photos stay on this device, nothing was uploaded.</p>
        <button
          className="btn btn-primary btn-lg"
          onClick={() => { this.setState({ error: null }); this.props.onReset(); }}
        >
          Back to start
        </button>
      </main>
    );
  }
}
