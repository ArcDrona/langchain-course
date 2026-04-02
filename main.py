import os

from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

from dotenv import load_dotenv

load_dotenv()


def main():
    print("Hello from langchain-course!")
    information = """
    Virat Kohli[a] (born 5 November 1988) is an Indian international cricketer and the former all-format captain of the Indian national cricket team.[3] He is a right-handed batter and occasional right-arm medium pace bowler. Considered one of the greatest all-format batsmen in the history of cricket, he has been his batting skills, records and ability to lead his team to victory.[4] Kohli has the most centuries in ODIs and the second-most centuries in international cricket with 85 tons across all formats. He is also the leading run-scorer in the Indian Premier League.[5] Kohli is the most successful Test captain of India with most wins and 3 consecutive Test mace retainments.[6] He is the only batter to earn 900+ rating points across all 3 formats.[7]

Kohli was the captain of the 2008 U19 World Cup winning team and was a crucial member of the teams that won 2011 ODI World Cup, 2013 Champions Trophy, 2024 T20 World Cup, and 2025 Champions Trophy. He plays for Royal Challengers Bengaluru in the Indian Premier League and for Delhi in domestic cricket. In 2013, Kohli was ranked number one in the ODI batting rankings. In 2015, he achieved the same in T20I.[8] In 2018, he was ranked number one in Test, making him the only Indian to hold the number one spot in all three formats. He is the first player to score 20,000 runs in a decade. He was the Cricketer of the Decade for 2011 to 2020.[9]

Kohli has won ten ICC Awards, making him the most awarded player in international cricket history. He won the ODI Player of the Year award four times in 2012, 2017, 2018, and 2023. He won the Cricketer of the Year award, on two occasions, in 2017 and 2018. In 2018, he became the first player to win all three major awards including Cricketer of the Year, ODI Player of the Year and Test Player of the Year in the same year. He was honored with the Spirit of Cricket Award in 2019 and given the Cricketer of the Decade and ODI Cricketer of the Decade in 2020. Kohli was named the Wisden Leading Cricketer in the World for three consecutive years.

Kohli has the most Player of the Series and second most Player of the Match awards to his name in all three formats combined. He was honoured with the Arjuna Award in 2013, the Padma Shri in 2017, and India's highest sporting honour, the Khel Ratna Award, in 2018. Time included him on its 100 most influential people in the world list in 2018. Kohli has been deemed one of the most commercially viable athletes, with estimated earnings of ₹634 crore (US$75 million) in the year 2022.

After winning the 2024 T20 World Cup and winning the Player of the Match award in the final, Kohli announced his retirement from T20Is.[10] On 12 May 2025, aged 36, he announced his retirement from the Test format.[11] He is married to actress Anushka Sharma, and they have two children named Vamika and Akaay Kohli.
    """

    summary_template = """
                        Given the following information about a person:

                        {information}

                        Please provide:
                        1. A short summary of the person
                        2. Two interesting facts about them
                        """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

    model_name = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    llm = ChatOllama(temperature=0, model=model_name)
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": information})
    print(response.content)
    
if __name__ == "__main__":
    main()
