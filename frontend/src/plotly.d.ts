// The "basic" Plotly bundle (scatter, bar, pie) ships without type declarations.
declare module "plotly.js-basic-dist-min" {
  export interface PlotlyHTMLElement extends HTMLDivElement {
    on(event: string, handler: (event: any) => void): void;
    removeAllListeners?(event?: string): void;
  }
  const Plotly: {
    react(el: HTMLElement, data: any[], layout?: any, config?: any): Promise<PlotlyHTMLElement>;
    purge(el: HTMLElement): void;
    Plots: { resize(el: HTMLElement): void };
  };
  export default Plotly;
}
