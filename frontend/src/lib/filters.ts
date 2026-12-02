/** UI-level filter state (date fields are local `YYYY-MM-DD` input values). */
export interface FilterState {
  damage_type: string;
  priority_level: string;
  status: string;
  date_from: string;
  date_to: string;
  min_confidence: string;
  q: string;
}

export const EMPTY_FILTERS: FilterState = {
  damage_type: "",
  priority_level: "",
  status: "",
  date_from: "",
  date_to: "",
  min_confidence: "",
  q: "",
};

export type FilterField = keyof FilterState;
