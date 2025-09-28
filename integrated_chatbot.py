import pandas as pd
import re
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime


class GroundwaterChatbot:
    def __init__(self, csv_path="data/ingres_final_dataset.csv"):
        """Initialize the chatbot with data loading and preparation"""
        try:
            self.df = pd.read_csv(csv_path)
            print(f"✅ Successfully loaded dataset from {csv_path}")
        except FileNotFoundError:
            print(f"❌ File not found: {csv_path}")
            self.df = self.create_sample_data()
            print("📊 Using sample data for demonstration")
        except Exception as e:
            print(f"❌ Error loading data: {str(e)}")
            self.df = self.create_sample_data()
            print("📊 Using sample data for demonstration")

        # Clean up the data
        self.prepare_data()

        print("✅ Chatbot initialized successfully")
        print(f"📊 Loaded {len(self.df)} records")
        print(f"🏛 States: {self.df['state'].nunique()}")
        print(f"🏘 Districts: {self.df['district'].nunique()}")
        years_list = sorted(self.df['year'].unique())
        print(f"📅 Years: {years_list}")

    def create_sample_data(self):
        """Create sample groundwater data for demonstration"""
        states_data = {
            'Karnataka': {
                'districts': ['Bangalore Urban', 'Mysore', 'Hassan', 'Kodagu', 'Chikmagalur'],
                'base_extraction': 15000, 'base_recharge': 18000, 'base_stage': 83.3
            },
            'Gujarat': {
                'districts': ['Ahmedabad', 'Mehsana', 'Patan', 'Banaskantha', 'Kutch'],
                'base_extraction': 22000, 'base_recharge': 19500, 'base_stage': 112.8
            },
            'Punjab': {
                'districts': ['Amritsar', 'Ludhiana', 'Jalandhar', 'Patiala', 'Bathinda'],
                'base_extraction': 28000, 'base_recharge': 21000, 'base_stage': 133.3
            },
            'Tamil Nadu': {
                'districts': ['Chennai', 'Coimbatore', 'Madurai', 'Tiruchirappalli', 'Salem'],
                'base_extraction': 18500, 'base_recharge': 16800, 'base_stage': 110.1
            },
            'Maharashtra': {
                'districts': ['Mumbai', 'Pune', 'Nagpur', 'Nashik', 'Aurangabad'],
                'base_extraction': 21000, 'base_recharge': 24500, 'base_stage': 85.7
            },
            'Rajasthan': {
                'districts': ['Jaipur', 'Jodhpur', 'Udaipur', 'Bikaner', 'Ajmer'],
                'base_extraction': 19500, 'base_recharge': 15200, 'base_stage': 128.3
            }
        }

        data = []
        years = [2017, 2018, 2019, 2020]

        for state, info in states_data.items():
            for district in info['districts']:
                for year in years:
                    variation = np.random.uniform(0.85, 1.15)
                    district_variation = np.random.uniform(0.7, 1.3)

                    extraction = info['base_extraction'] * variation * district_variation / len(info['districts'])
                    recharge = info['base_recharge'] * variation * district_variation / len(info['districts'])
                    stage = (extraction / recharge) * 100 if recharge > 0 else 0

                    if stage > 100:
                        category = 'Over-Exploited'
                    elif stage > 70:
                        category = 'Critical'
                    elif stage > 50:
                        category = 'Semi-Critical'
                    else:
                        category = 'Safe'

                    net_availability = max(0, recharge - extraction)

                    data.append({
                        'state': state,
                        'district': district,
                        'year': year,
                        'assessment_year': f"{year}-{year + 1}",
                        'annual_recharge_ham_total': recharge,
                        'annual_extractable_resource_ham_total': recharge * 0.92,
                        'annual_extraction_ham_total': extraction,
                        'stage_of_extraction_pct_total': stage,
                        'net_availability_future_use_ham_total': net_availability,
                        'category_derived': category
                    })

        return pd.DataFrame(data)

    def prepare_data(self):
        """Clean and prepare the dataset"""
        self.df['state'] = self.df['state'].str.strip().str.title()
        self.df['district'] = self.df['district'].str.strip().str.title()

        numeric_cols = ['annual_recharge_ham_total', 'annual_extractable_resource_ham_total',
                        'annual_extraction_ham_total', 'stage_of_extraction_pct_total',
                        'net_availability_future_use_ham_total']

        for col in numeric_cols:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')

        if 'assessment_year' in self.df.columns:
            self.df['year'] = self.df['assessment_year'].apply(self.extract_year)
        elif 'year' not in self.df.columns:
            self.df['year'] = 2017

        if 'category_derived' not in self.df.columns:
            self.df['category_derived'] = self.df['stage_of_extraction_pct_total'].apply(
                lambda x: self.get_category_from_stage(x)
            )

        years_available = sorted(self.df['year'].unique())
        print(f"✅ Data prepared. Available years: {years_available}")

    def get_category_from_stage(self, stage):
        """Determine category from extraction stage"""
        if pd.isna(stage):
            return "Unknown"
        elif stage > 100:
            return "Over-Exploited"
        elif stage > 70:
            return "Critical"
        elif stage > 50:
            return "Semi-Critical"
        else:
            return "Safe"

    def extract_year(self, year_str):
        """Extract year from formats like '2016-2017' or '2020'"""
        if pd.isna(year_str):
            return 2017

        year_str = str(year_str)
        years = re.findall(r'\b(20\d{2})\b', year_str)
        if years:
            return int(years[0])

        years = re.findall(r'\b(\d{4})\b', year_str)
        if years:
            return int(years[0])

        return 2017

    def normalize_text(self, text):
        """Normalize text for matching"""
        return str(text).strip().lower()

    def find_locations(self, query):
        """Find state/district matches in query"""
        query_norm = self.normalize_text(query)
        states, districts = [], []

        for state in self.df['state'].unique():
            if self.normalize_text(state) in query_norm:
                states.append(state)

        for district in self.df['district'].unique():
            if self.normalize_text(district) in query_norm:
                districts.append(district)

        return states, districts

    def extract_years_from_query(self, query):
        """Extract years mentioned in query"""
        years = re.findall(r'\b(20\d{2})\b', query)
        return [int(y) for y in years] if years else []

    def get_stage_status(self, stage_pct):
        """Get status based on extraction stage"""
        if pd.isna(stage_pct):
            return {"status": "Unknown", "color": "#6c757d", "icon": "❓"}
        elif stage_pct > 100:
            return {"status": "Over-Exploited", "color": "#dc3545", "icon": "🚨"}
        elif stage_pct > 70:
            return {"status": "Critical", "color": "#fd7e14", "icon": "⚠️"}
        elif stage_pct > 50:
            return {"status": "Semi-Critical", "color": "#ffc107", "icon": "⚡"}
        else:
            return {"status": "Safe", "color": "#28a745", "icon": "✅"}

    def format_number(self, num):
        """Format numbers for display"""
        if pd.isna(num):
            return "N/A"

        if abs(num) >= 10000000:
            return f"{num / 10000000:.1f}M"
        elif abs(num) >= 100000:
            return f"{num / 100000:.1f}L"
        elif abs(num) >= 1000:
            return f"{num / 1000:.1f}K"
        else:
            return f"{num:.1f}"

    def create_state_overview_chart(self, state_data, state_name):
        """Create comprehensive charts for a state"""
        if state_data.empty:
            return None

        try:
            latest_data = state_data.loc[state_data.groupby('district')['year'].idxmax()]

            if latest_data.empty:
                return None

            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=(
                    'Extraction vs Recharge by District',
                    'Stage of Extraction by District',
                    'Category Distribution',
                    'Net Availability by District'
                ),
                specs=[[{"type": "bar"}, {"type": "bar"}],
                       [{"type": "pie"}, {"type": "bar"}]],
                vertical_spacing=0.15,
                horizontal_spacing=0.1
            )

            # Chart 1: Extraction vs Recharge
            fig.add_trace(
                go.Bar(name='Extraction', x=latest_data['district'],
                       y=latest_data['annual_extraction_ham_total'],
                       marker_color='#dc3545'),
                row=1, col=1
            )
            fig.add_trace(
                go.Bar(name='Recharge', x=latest_data['district'],
                       y=latest_data['annual_recharge_ham_total'],
                       marker_color='#007bff'),
                row=1, col=1
            )

            # Chart 2: Stage of Extraction
            colors = [self.get_stage_status(stage)["color"]
                      for stage in latest_data['stage_of_extraction_pct_total']]
            fig.add_trace(
                go.Bar(x=latest_data['district'],
                       y=latest_data['stage_of_extraction_pct_total'],
                       marker_color=colors, showlegend=False),
                row=1, col=2
            )

            # Chart 3: Category Distribution
            category_counts = latest_data['category_derived'].value_counts()
            colors_pie = ['#28a745' if cat == 'Safe' else '#ffc107' if cat == 'Semi-Critical'
            else '#fd7e14' if cat == 'Critical' else '#dc3545'
                          for cat in category_counts.index]

            fig.add_trace(
                go.Pie(labels=category_counts.index, values=category_counts.values,
                       showlegend=False, marker_colors=colors_pie),
                row=2, col=1
            )

            # Chart 4: Net Availability
            fig.add_trace(
                go.Bar(x=latest_data['district'],
                       y=latest_data['net_availability_future_use_ham_total'],
                       marker_color='#28a745', showlegend=False),
                row=2, col=2
            )

            fig.update_layout(
                title_text=f"{state_name} - Groundwater Analysis Dashboard",
                showlegend=True, height=800, plot_bgcolor='white'
            )

            fig.update_xaxes(tickangle=45)
            return fig

        except Exception as e:
            print(f"Error creating chart: {e}")
            return None

    def create_comparison_chart(self, state1_data, state2_data, state1_name, state2_name):
        """Create comparison chart between two states"""
        try:
            latest_data1 = state1_data.loc[state1_data.groupby('district')['year'].idxmax()]
            latest_data2 = state2_data.loc[state2_data.groupby('district')['year'].idxmax()]

            state1_totals = {
                'extraction': latest_data1['annual_extraction_ham_total'].sum(),
                'recharge': latest_data1['annual_recharge_ham_total'].sum(),
                'avg_stage': latest_data1['stage_of_extraction_pct_total'].mean()
            }

            state2_totals = {
                'extraction': latest_data2['annual_extraction_ham_total'].sum(),
                'recharge': latest_data2['annual_recharge_ham_total'].sum(),
                'avg_stage': latest_data2['stage_of_extraction_pct_total'].mean()
            }

            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=(
                    'Total Extraction Comparison',
                    'Total Recharge Comparison',
                    'Average Extraction Stage',
                    'Category Distribution'
                ),
                specs=[[{"type": "bar"}, {"type": "bar"}],
                       [{"type": "bar"}, {"type": "bar"}]]
            )

            # Extraction comparison
            fig.add_trace(
                go.Bar(x=[state1_name, state2_name],
                       y=[state1_totals['extraction'], state2_totals['extraction']],
                       marker_color=['#667eea', '#764ba2'], showlegend=False),
                row=1, col=1
            )

            # Recharge comparison
            fig.add_trace(
                go.Bar(x=[state1_name, state2_name],
                       y=[state1_totals['recharge'], state2_totals['recharge']],
                       marker_color=['#10b981', '#059669'], showlegend=False),
                row=1, col=2
            )

            # Stage comparison
            colors = [self.get_stage_status(state1_totals['avg_stage'])["color"],
                      self.get_stage_status(state2_totals['avg_stage'])["color"]]
            fig.add_trace(
                go.Bar(x=[state1_name, state2_name],
                       y=[state1_totals['avg_stage'], state2_totals['avg_stage']],
                       marker_color=colors, showlegend=False),
                row=2, col=1
            )

            # Category distribution
            cat1 = latest_data1['category_derived'].value_counts()
            cat2 = latest_data2['category_derived'].value_counts()

            all_categories = list(set(cat1.index.tolist() + cat2.index.tolist()))
            cat1_values = [cat1.get(cat, 0) for cat in all_categories]
            cat2_values = [cat2.get(cat, 0) for cat in all_categories]

            fig.add_trace(
                go.Bar(x=all_categories, y=cat1_values, name=state1_name,
                       marker_color='#667eea'), row=2, col=2
            )
            fig.add_trace(
                go.Bar(x=all_categories, y=cat2_values, name=state2_name,
                       marker_color='#764ba2'), row=2, col=2
            )

            fig.update_layout(
                title_text=f"🔍 {state1_name} vs {state2_name} - Groundwater Comparison",
                height=800, plot_bgcolor='white'
            )

            return fig

        except Exception as e:
            print(f"Error creating comparison chart: {e}")
            return None

    def handle_query(self, query):
        """Main query handler"""
        query_lower = query.lower()
        states, districts = self.find_locations(query)
        years = self.extract_years_from_query(query)

        if any(word in query_lower for word in ['vs', 'versus', 'compare', 'comparison']):
            return self.handle_comparison_query(query, states, districts, years)
        elif states:
            return self.get_state_summary(states[0], years)
        elif districts:
            return self.get_district_summary(districts[0], years)
        elif 'critical' in query_lower or 'worst' in query_lower:
            return self.get_critical_areas()
        elif 'safe' in query_lower or 'best' in query_lower:
            return self.get_safe_areas()
        elif 'national' in query_lower or 'india' in query_lower:
            return self.get_national_summary()
        elif 'highest extraction' in query_lower:
            return self.get_highest_extraction_states()
        else:
            return {
                "answer": """Please specify a query type:

🔍 **State Analysis:** "Groundwater summary of [State]"
🚨 **Critical Areas:** "Show critical groundwater areas"
✅ **Safe Areas:** "Show safe groundwater areas"
⚖️ **Comparison:** "Compare [State A] vs [State B]"
🇮🇳 **National:** "National groundwater summary"

Try: "Groundwater summary of Karnataka" or "Compare Punjab vs Gujarat"
                """,
                "charts": []
            }

    def handle_comparison_query(self, query, states, districts, years):
        """Handle comparison queries"""
        if len(states) >= 2:
            return self.compare_states(states[0], states[1], years)
        elif len(states) == 1:
            query_lower = query.lower()
            for pattern in ['vs', 'versus', 'and', 'with']:
                if pattern in query_lower:
                    parts = query_lower.split(pattern)
                    if len(parts) >= 2:
                        second_states, _ = self.find_locations(parts[1])
                        if second_states and second_states[0] != states[0]:
                            return self.compare_states(states[0], second_states[0], years)

        available_states = sorted(self.df['state'].unique())[:8]
        return {
            "answer": f"""⚖️ **Comparison Query Help**

To compare states, use these formats:
• "Compare Karnataka vs Tamil Nadu"
• "Gujarat versus Punjab groundwater"

**Available states:** {', '.join(available_states)}...

**Example:** "Compare Punjab vs Gujarat"
            """,
            "charts": []
        }

    def compare_states(self, state1_name, state2_name, years=None):
        """Compare two states in detail"""
        state1_data = self.df[self.df['state'].str.contains(state1_name, case=False, na=False)]
        state2_data = self.df[self.df['state'].str.contains(state2_name, case=False, na=False)]

        if state1_data.empty or state2_data.empty:
            return {
                "answer": f"❌ Could not find data for both {state1_name} and {state2_name}",
                "charts": []
            }

        if years:
            state1_data = state1_data[state1_data['year'].isin(years)]
            state2_data = state2_data[state2_data['year'].isin(years)]

        latest_data1 = state1_data.loc[state1_data.groupby('district')['year'].idxmax()]
        latest_data2 = state2_data.loc[state2_data.groupby('district')['year'].idxmax()]

        state1_totals = {
            'extraction': latest_data1['annual_extraction_ham_total'].sum(),
            'recharge': latest_data1['annual_recharge_ham_total'].sum(),
            'avg_stage': latest_data1['stage_of_extraction_pct_total'].mean(),
            'districts': len(latest_data1),
            'critical_districts': len(latest_data1[latest_data1['stage_of_extraction_pct_total'] > 100])
        }

        state2_totals = {
            'extraction': latest_data2['annual_extraction_ham_total'].sum(),
            'recharge': latest_data2['annual_recharge_ham_total'].sum(),
            'avg_stage': latest_data2['stage_of_extraction_pct_total'].mean(),
            'districts': len(latest_data2),
            'critical_districts': len(latest_data2[latest_data2['stage_of_extraction_pct_total'] > 100])
        }

        response = f"⚖️ **Groundwater Comparison: {state1_name.title()} vs {state2_name.title()}**\n\n"

        response += "📊 **Key Metrics Comparison:**\n\n"
        response += f"**{state1_name.title()}:**\n"
        response += f"• Districts: {state1_totals['districts']}\n"
        response += f"• Total Extraction: {self.format_number(state1_totals['extraction'])} HAM\n"
        response += f"• Total Recharge: {self.format_number(state1_totals['recharge'])} HAM\n"
        response += f"• Average Stage: {state1_totals['avg_stage']:.1f}% {self.get_stage_status(state1_totals['avg_stage'])['icon']}\n"
        response += f"• Critical Districts: {state1_totals['critical_districts']}\n\n"

        response += f"**{state2_name.title()}:**\n"
        response += f"• Districts: {state2_totals['districts']}\n"
        response += f"• Total Extraction: {self.format_number(state2_totals['extraction'])} HAM\n"
        response += f"• Total Recharge: {self.format_number(state2_totals['recharge'])} HAM\n"
        response += f"• Average Stage: {state2_totals['avg_stage']:.1f}% {self.get_stage_status(state2_totals['avg_stage'])['icon']}\n"
        response += f"• Critical Districts: {state2_totals['critical_districts']}\n\n"

        response += "🎯 **Key Insights:**\n"

        higher_extraction = state1_name if state1_totals['extraction'] > state2_totals['extraction'] else state2_name
        extraction_diff = abs(state1_totals['extraction'] - state2_totals['extraction'])
        response += f"• **Higher Extraction:** {higher_extraction.title()} (+{self.format_number(extraction_diff)} HAM)\n"

        better_recharge = state1_name if state1_totals['recharge'] > state2_totals['recharge'] else state2_name
        recharge_diff = abs(state1_totals['recharge'] - state2_totals['recharge'])
        response += f"• **Better Recharge:** {better_recharge.title()} (+{self.format_number(recharge_diff)} HAM)\n"

        safer_state = state1_name if state1_totals['avg_stage'] < state2_totals['avg_stage'] else state2_name
        stage_diff = abs(state1_totals['avg_stage'] - state2_totals['avg_stage'])
        response += f"• **Safer Extraction:** {safer_state.title()} (-{stage_diff:.1f}% extraction stage)\n"

        response += "\n💡 **Recommendations:**\n"
        if state1_totals['avg_stage'] > 100 or state2_totals['avg_stage'] > 100:
            response += "• Immediate water conservation measures needed\n"
            response += "• Implement rainwater harvesting programs\n"
        else:
            response += "• Continue sustainable groundwater practices\n"
            response += "• Monitor extraction levels regularly\n"

        chart = self.create_comparison_chart(state1_data, state2_data,
                                             state1_name.title(), state2_name.title())

        return {"answer": response, "charts": [chart] if chart else []}

    def get_state_summary(self, state_name, years=None):
        """Get comprehensive summary for a state"""
        state_data = self.df[self.df['state'].str.contains(state_name, case=False, na=False)]

        if state_data.empty:
            available_states = sorted(self.df['state'].unique())[:10]
            return {
                "answer": f"❌ No data found for '{state_name}'. Available states: {', '.join(available_states)}...",
                "charts": []
            }

        if years:
            year_data = state_data[state_data['year'].isin(years)]
            if year_data.empty:
                available_years = sorted(state_data['year'].unique())
                return {
                    "answer": f"❌ No data for {state_name} in {years}. Available years: {available_years}",
                    "charts": []
                }
            state_data = year_data

        latest_data = state_data.loc[state_data.groupby('district')['year'].idxmax()]

        total_extraction = latest_data['annual_extraction_ham_total'].sum()
        total_recharge = latest_data['annual_recharge_ham_total'].sum()
        avg_stage = latest_data['stage_of_extraction_pct_total'].mean()
        total_availability = latest_data['net_availability_future_use_ham_total'].sum()
        category_dist = latest_data['category_derived'].value_counts()

        state_title = state_name.title()
        response = f"🌊 **Groundwater Summary - {state_title}**\n\n"

        response += "📊 **Overall Statistics:**\n"
        response += f"• Total Districts: {len(latest_data)}\n"
        response += f"• Total Extraction: {self.format_number(total_extraction)} HAM\n"
        response += f"• Total Recharge: {self.format_number(total_recharge)} HAM\n"
        response += f"• Average Stage: {avg_stage:.1f}%\n"
        response += f"• Net Availability: {self.format_number(total_availability)} HAM\n\n"

        response += "🎯 **Category Distribution:**\n"
        for category, count in category_dist.items():
            percentage = (count / len(latest_data)) * 100
            response += f"• {category}: {count} districts ({percentage:.1f}%)\n"

        response += "\n**🏆 Top Districts by Extraction:**\n"
        top_extraction = latest_data.nlargest(5, 'annual_extraction_ham_total')
        for i, (_, row) in enumerate(top_extraction.iterrows(), 1):
            status = self.get_stage_status(row['stage_of_extraction_pct_total'])
            formatted_extraction = self.format_number(row['annual_extraction_ham_total'])
            response += f"{i}. {row['district']}: {formatted_extraction} HAM {status['icon']}\n"

        response += "\n**⚠️ Critical Districts (>100% extraction):**\n"
        critical = latest_data[latest_data['stage_of_extraction_pct_total'] > 100]
        if critical.empty:
            response += "✅ No districts with over-extraction!\n"
        else:
            for _, row in critical.iterrows():
                response += f"• {row['district']}: {row['stage_of_extraction_pct_total']:.1f}% 🚨\n"

        chart = self.create_state_overview_chart(state_data, state_name.title())
        return {"answer": response, "charts": [chart] if chart else []}

    def get_district_summary(self, district_name, years=None):
        """Get summary for a specific district"""
        district_data = self.df[self.df['district'].str.contains(district_name, case=False, na=False)]

        if district_data.empty:
            return {"answer": f"❌ No data found for district '{district_name}'.", "charts": []}

        if years:
            year_data = district_data[district_data['year'].isin(years)]
            if year_data.empty:
                available_years = sorted(district_data['year'].unique())
                return {
                    "answer": f"❌ No data for {district_name} in {years}. Available years: {available_years}",
                    "charts": []
                }
            district_data = year_data

        latest = district_data.loc[district_data['year'].idxmax()]
        status = self.get_stage_status(latest['stage_of_extraction_pct_total'])

        response = f"📍 **{district_name.title()} District Summary**\n\n"
        response += f"*State:* {latest['state']}\n"
        response += f"*Year:* {latest['year']}\n"
        response += f"*Status:* {status['icon']} {status['status']}\n\n"

        response += "📊 **Key Metrics:**\n"
        response += f"• Extraction: {self.format_number(latest['annual_extraction_ham_total'])} HAM\n"
        response += f"• Recharge: {self.format_number(latest['annual_recharge_ham_total'])} HAM\n"
        response += f"• Stage: {latest['stage_of_extraction_pct_total']:.1f}%\n"
        response += f"• Category: {latest['category_derived']}\n"
        response += f"• Net Availability: {self.format_number(latest['net_availability_future_use_ham_total'])} HAM\n"

        return {"answer": response, "charts": []}

    def get_critical_areas(self):
        """Get areas with critical extraction levels"""
        latest_data = self.df.loc[self.df.groupby(['state', 'district'])['year'].idxmax()]
        critical = latest_data[latest_data['stage_of_extraction_pct_total'] > 100].copy()

        if critical.empty:
            return {"answer": "✅ Good news! No areas currently show over-extraction (>100%).", "charts": []}

        critical = critical.sort_values('stage_of_extraction_pct_total', ascending=False)

        response = "🚨 **Critical Groundwater Areas (Over-Exploitation)**\n\n"
        response += f"Found {len(critical)} areas with extraction >100%:\n\n"

        for i, (_, row) in enumerate(critical.head(10).iterrows(), 1):
            response += f"{i}. {row['district']}, {row['state']}\n"
            response += f"   • Stage: {row['stage_of_extraction_pct_total']:.1f}% 🚨\n"
            formatted_extraction = self.format_number(row['annual_extraction_ham_total'])
            response += f"   • Extraction: {formatted_extraction} HAM\n"
            response += f"   • Category: {row['category_derived']}\n\n"

        return {"answer": response, "charts": []}

    def get_safe_areas(self):
        """Get areas with safe extraction levels"""
        latest_data = self.df.loc[self.df.groupby(['state', 'district'])['year'].idxmax()]
        safe = latest_data[latest_data['stage_of_extraction_pct_total'] <= 50].copy()

        if safe.empty:
            return {"answer": "No areas found with extraction ≤50%.", "charts": []}

        safe = safe.sort_values('stage_of_extraction_pct_total')

        response = "✅ **Safe Groundwater Areas**\n\n"
        response += f"Found {len(safe)} areas with safe extraction (≤50%):\n\n"

        for i, (_, row) in enumerate(safe.head(10).iterrows(), 1):
            response += f"{i}. {row['district']}, {row['state']}\n"
            response += f"   • Stage: {row['stage_of_extraction_pct_total']:.1f}% ✅\n"
            formatted_extraction = self.format_number(row['annual_extraction_ham_total'])
            response += f"   • Extraction: {formatted_extraction} HAM\n"
            response += f"   • Category: {row['category_derived']}\n\n"

        return {"answer": response, "charts": []}

    def get_national_summary(self):
        """Get national level summary"""
        latest_data = self.df.loc[self.df.groupby(['state', 'district'])['year'].idxmax()]

        # National totals
        total_extraction = latest_data['annual_extraction_ham_total'].sum()
        total_recharge = latest_data['annual_recharge_ham_total'].sum()
        avg_stage = latest_data['stage_of_extraction_pct_total'].mean()

        # Category distribution
        category_dist = latest_data['category_derived'].value_counts()

        response = "🇮🇳 **National Groundwater Summary**\n\n"
        response += "📊 **Overall Statistics:**\n"
        response += f"• Total States: {latest_data['state'].nunique()}\n"
        response += f"• Total Districts: {len(latest_data)}\n"
        response += f"• Total Extraction: {self.format_number(total_extraction)} HAM\n"
        response += f"• Total Recharge: {self.format_number(total_recharge)} HAM\n"
        response += f"• National Average Stage: {avg_stage:.1f}%\n\n"

        response += "📈 **Category Distribution:**\n"
        for category, count in category_dist.items():
            percentage = (count / len(latest_data)) * 100
            response += f"• {category}: {count} areas ({percentage:.1f}%)\n"

        # Top states by extraction
        state_extraction = latest_data.groupby('state')['annual_extraction_ham_total'].sum().sort_values(
            ascending=False)
        response += "\n**🏆 Top States by Extraction:**\n"
        for i, (state, extraction) in enumerate(state_extraction.head(5).items(), 1):
            response += f"{i}. {state}: {self.format_number(extraction)} HAM\n"

        return {"answer": response, "charts": []}

    def get_highest_extraction_states(self):
        """Get states with highest extraction levels"""
        latest_data = self.df.loc[self.df.groupby(['state', 'district'])['year'].idxmax()]

        # Group by state and calculate totals
        state_stats = latest_data.groupby('state').agg({
            'annual_extraction_ham_total': 'sum',
            'annual_recharge_ham_total': 'sum',
            'stage_of_extraction_pct_total': 'mean'
        }).reset_index()

        state_stats = state_stats.sort_values('annual_extraction_ham_total', ascending=False)

        response = "📊 **States with Highest Groundwater Extraction**\n\n"

        for i, row in enumerate(state_stats.head(10).iterrows(), 1):
            _, data = row
            state = data['state']
            extraction = data['annual_extraction_ham_total']
            recharge = data['annual_recharge_ham_total']
            stage = data['stage_of_extraction_pct_total']
            status = self.get_stage_status(stage)

            response += f"{i}. **{state}**\n"
            response += f"   • Extraction: {self.format_number(extraction)} HAM\n"
            response += f"   • Recharge: {self.format_number(recharge)} HAM\n"
            response += f"   • Average Stage: {stage:.1f}% {status['icon']}\n"
            response += f"   • Status: {status['status']}\n\n"

        return {"answer": response, "charts": []}


# For testing purposes
if __name__ == "__main__":
    try:
        bot = GroundwaterChatbot()

        # Test basic functionality
        print("\n" + "=" * 50)
        print("Testing INGRES Groundwater Chatbot")
        print("=" * 50)

        test_queries = [
            "groundwater summary of Karnataka",
            "compare Punjab vs Gujarat",
            "show critical groundwater areas",
            "national groundwater summary"
        ]

        for query in test_queries:
            print(f"\n🔍 Query: {query}")
            print("-" * 30)
            response = bot.handle_query(query)
            print(response["answer"][:500] + "..." if len(response["answer"]) > 500 else response["answer"])
            if response.get("charts"):
                print(f"📊 Generated {len(response['charts'])} chart(s)")
            print()

    except Exception as e:
        print(f"❌ Error during testing: {e}")
        import traceback

        traceback.print_exc()